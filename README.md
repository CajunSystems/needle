# Needle

Pluggable hybrid search for Java: **BM25 + vector similarity, fused with Reciprocal Rank Fusion**,
on a single embedded Lucene index. See [docs/PROPOSAL.md](docs/PROPOSAL.md) for the design and roadmap.

Requires Java 21. Build with the bundled wrapper (`./mvnw`) - no Maven install needed.

## Library

```java
try (Needle needle = Needle.builder()
        .indexDir(Path.of(".needle"))                       // omit for in-memory
        .embedder(OpenAiCompatibleEmbedder.builder()        // or OnnxEmbedder.createDefault(),
                .baseUrl("http://localhost:11434/v1")       // or omit for BM25-only
                .model("nomic-embed-text").dimensions(768).build())
        .build()) {

    needle.index(new Document("doc-1", "Lucene provides BM25 and HNSW search.",
            Map.of("team", "search")));

    SearchResult result = needle.search(
            SearchRequest.of("vector search").withTopK(5).withFilters(Map.of("team", "search")));

    for (Hit hit : result.hits()) {
        System.out.println(hit.chunk().docId() + " " + hit.score() + " " + hit.stageRanks());
    }
}
```

Re-indexing a document id replaces it. `SearchMode.LEXICAL` / `SEMANTIC` / `HYBRID` (default) select
the retrievers; every result carries its rank per retriever and the result has a per-stage timing trace.

`Needle.builder().readOnly(true)` opens an existing index for searching only (no write lock, no commits).

Swap any stage by implementing an interface from `dev.needle.api.spi`
(`Chunker`, `Embedder`, `Fuser`, `Reranker`, `QueryRewriter`, `DocumentSource`) and passing it to the builder.

## CLI

```bash
./mvnw package
alias needle='java --enable-native-access=ALL-UNNAMED -jar needle-cli/target/needle.jar'

needle index ./docs                      # BM25 + offline hashing embedder (lexical overlap, not semantics)
needle query "disk full error" --explain

# real semantic search with no API key: a model runs in-process (see below)
needle index ./docs --embedder onnx
needle query "how do I rotate api keys" --embedder onnx

# real semantic search with any OpenAI-compatible server
needle index ./docs --embedder openai --embed-url http://localhost:11434/v1 \
       --embed-model nomic-embed-text --embed-dims 768
needle query "how do I rotate keys" --embedder openai --embed-url http://localhost:11434/v1 \
       --embed-model nomic-embed-text --embed-dims 768
```

Use the same embedder options for `index` and `query`. Re-running `index` updates documents by path;
add `--prune` to also remove documents that no longer exist on disk (only for an index dedicated to that
source). `query` opens the index read-only, so it never blocks on, or conflicts with, a running `index`.
OpenAI `text-embedding-3-*` models default to `--embed-dims 1024` to fit Lucene's limit.

## Chunking

`needle index` splits Markdown and HTML at their headings (`--chunker auto`, the default) and everything
else by size (`RecursiveChunker`: paragraphs, then lines, sentences, words; 1000 characters, 150 overlap).

A heading-aware chunk is a section, together with its subsections when they fit, and starts with its
heading path:

```
Guide > Install > macOS

Drag the app to Applications, then ...
```

The path is also stored as `section` metadata and shown with each hit. A passage that never repeats the
words of its headings ("drag the app...") still matches a query about installing on macOS, and a reader
can see where a hit came from. Fenced code blocks are never split unless one alone exceeds the limit,
`#` lines inside them are not headings, and YAML front matter is dropped. HTML is converted to Markdown
on read (headings, lists, code and tables kept; scripts, styles, navigation and footers dropped), and its
`<title>` is stored as `title` metadata.

Measured on uv's documentation (63 hand-written pages at tag 0.8.0; 35 queries written and labelled
before the runs, by the same author as this chunker, so treat it as a sanity check rather than a
benchmark), ONNX embedder, `recursive` -> `auto`:

| | LEXICAL | SEMANTIC | HYBRID |
|---|---|---|---|
| recall@5 | 0.790 -> 0.843 | 0.833 -> 0.900 | 0.814 -> 0.929 |
| nDCG@10 | 0.729 -> 0.770 | 0.818 -> 0.820 | 0.805 -> 0.828 |

The direction is consistent for recall@5 in LEXICAL and HYBRID: no query got worse, and each 95% paired
bootstrap interval lies above zero. Corrected for the six comparisons in this table (Bonferroni), those
intervals reach down to zero, so on 35 queries this is suggestive rather than established. The nDCG@10
gains are within noise and SEMANTIC is unchanged. The index had 45% more chunks (821 vs 566), since
sections are often shorter than the size limit, so embedding takes proportionally longer. The queries
and judgments are in [`docs/eval/`](docs/eval/README.md), with the steps to reproduce.

`--chunker markdown` applies heading-aware splitting to every file, `--chunker recursive` restores the
size-only behaviour. From Java, pass `new FormatAwareChunker()` (or `MarkdownChunker`) to
`Needle.builder().chunker(...)`; the library default stays `RecursiveChunker`. `FormatAwareChunker` picks
by the `format` metadata that `FileSystemSource` sets, so documents from your own sources opt in with
`format=markdown`.

## PDF and Office documents

`needle index` also reads PDF, Word (`.docx`, `.doc`), PowerPoint, Excel, OpenDocument, RTF and EPUB
files, with [Apache Tika](https://tika.apache.org/). Their text goes through the same HTML-to-Markdown
conversion as web pages, so Word heading styles become headings and drive the chunking; PDFs rarely carry
heading structure and are chunked by size. The document title, author, content type and page count are
stored as metadata. `--text-only` skips these formats.

Indexing a directory means parsing files nobody vetted, so the parser is conservative. Nothing runs
outside the JVM: OCR (Tesseract) and Tika's external-program parsers are disabled even if installed, so a
scanned PDF without a text layer is skipped. Attachments and embedded files are not parsed. Files over 100
MB are skipped, text beyond 5 million characters is cut (`truncated=true`), and a file that takes longer
than 60 s is abandoned. Each of these, like a corrupt or encrypted file, is reported and skipped:

```
skipped (encrypted): reports/q3.pdf
skipped (unreadable: Missing root object specification in trailer.): scans/broken.pdf
```

From Java, add `needle-tika` and pass the parser to the source:

```java
new FileSystemSource(dir, FileSystemSource.DEFAULT_EXTENSIONS,
        List.of(TikaFileParser.builder().timeout(Duration.ofSeconds(30)).build()),
        (file, reason) -> log.warn("skipped {}: {}", file, reason));
```

`needle-tika` is a separate module because Tika, PDFBox and POI are large: about 45 MB of the CLI jar.

## In-process embeddings (no API key)

`--embedder onnx` runs a real sentence-transformer inside the JVM with ONNX Runtime: no key, no sidecar
and no network call at query time. This is the setting to reach for when `hashing` is too weak and you
do not want to depend on a hosted endpoint.

```bash
needle index ./docs --embedder onnx
needle query "how do I rotate api keys" --embedder onnx
```

```java
try (OnnxEmbedder embedder = OnnxEmbedder.createDefault()) {       // bge-small-en-v1.5, 384 dims
    Needle needle = Needle.builder().indexDir(dir).embedder(embedder).build();
}
```

The default model is [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions,
~127 MB). The first run downloads it to `~/.needle/models` and prints progress; later runs read it from
there and need no network. Needle pins the model's commit and the SHA-256 of every file, so the weights
behind an index cannot change under you - a download that does not match is refused and nothing is
cached. Override the location with `$NEEDLE_CACHE_DIR`, mirror with `$HF_ENDPOINT`, or set
`$NEEDLE_OFFLINE=1` to fail rather than download. For air-gapped machines, copy a prepared directory and
pass `--onnx-model-dir`.

ONNX Runtime uses every core by default: fastest, but a long indexing job will keep a laptop's fans
running. Set `$NEEDLE_ONNX_THREADS` (e.g. `2`) to cap it; this applies to the ONNX reranker too.

Unlike the other embedders, `OnnxEmbedder` holds a native session, so close it when you are done (the
CLI does). Tokenization is a pure-Java WordPiece implementation, tested for exact parity with Hugging
Face `tokenizers`, so there is no second native library to install.

On a 2019 Intel i7 laptop this embeds a short passage in ~6 ms. On a labelled set of 12 paraphrase
queries over 12 documents, moving from `hashing` to `onnx` took SEMANTIC nDCG@10 from 0.471 to 0.903 and
recall@1 from 0.083 to 0.833, with search latency unchanged. Measure it on your own data with
`needle eval` before trusting any of those numbers.

## Reranking

A reranker re-scores the best fused candidates with a cross-encoder, which is often the biggest single
quality gain over plain hybrid retrieval - but not on every corpus, and it costs far more time than the
retrieval itself, so measure before enabling it (below). The simplest one runs in-process, with no API key:

```bash
needle query "rotate api keys" --embedder onnx --reranker onnx            # --rerank-depth 50 by default
```

```java
try (OnnxReranker reranker = OnnxReranker.createDefault()) {   // ms-marco-MiniLM-L6-v2
    Needle needle = Needle.builder().indexDir(dir).embedder(embedder)
            .reranker(reranker).rerankDepth(20).build();
}
```

The default model is [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
(~91 MB, downloaded, pinned and verified exactly like the ONNX embedder; `--rerank-onnx-model-dir` for
air-gapped machines). It reranks English text; multilingual cross-encoders use a different tokenizer and
are reachable through `--reranker http`. A reranker writes nothing into the index, so it can be switched
on, off or changed without re-indexing.

Measured on [BEIR SciFact](https://github.com/beir-cellar/beir) (5,183 abstracts, 300 test queries),
HYBRID with the ONNX embedder, rerank depth 50, 2 threads on a 2019 Intel i7:

| metric | HYBRID | +rerank | difference, paired bootstrap 95% CI |
|---|---|---|---|
| nDCG@1 | 0.587 | 0.603 | +0.017 [-0.030, +0.067] |
| nDCG@10 | 0.705 | 0.710 | +0.005 [-0.024, +0.034] |
| MRR@10 | 0.672 | 0.683 | +0.011 [-0.023, +0.046] |
| recall@10 | 0.837 | 0.826 | -0.011 [-0.041, +0.019] |
| p50 latency | 5.5 ms | 2.3 s | |

No difference is significant at n=300: per query, 54 improved and 51 got worse on nDCG@10. That is an
inconclusive result, not evidence of a small effect: this set can only detect a change of about 0.04
nDCG@10, and its interval still allows a gain of up to about 0.03. Two caveats on the setup: the index
used the default chunking (1,000 characters, 150 overlap), which split the abstracts into ~2 chunks each,
so the reranker scored fragments rather than whole abstracts; and both latencies exclude query embedding
(~10 ms). Latency grows roughly linearly with `--rerank-depth` (about 46 ms per candidate here); quality
at other depths has not been measured. `needle eval --reranker onnx` shows what reranking does for your
data.

A remote reranker works the same way. Any Cohere/Jina/vLLM-style `/rerank` endpoint works:

```bash
export RERANK_API_KEY=...
needle query "rotate api keys" --reranker http --rerank-url https://api.jina.ai/v1/rerank \
       --rerank-model jina-reranker-v2-base-multilingual --rerank-depth 50
```

```java
Needle.builder().indexDir(dir).embedder(embedder)
        .reranker(HttpReranker.builder().url(url).model(model).apiKey(key).build())
        .rerankDepth(50)          // fused candidates sent to the reranker (never fewer than topK)
        .build();
```

`needle eval ... --reranker http ...` reports every mode with and without the reranker (`HYBRID`,
`HYBRID+rerank`) from one index snapshot, so you can see whether reranking earns its latency and cost on
your data. Any `Reranker` implementation can be plugged in the same way. Hugging Face TEI's `/rerank` uses
a different request shape and is not supported (Cohere, Jina and vLLM are).

Per request, `SearchRequest.withRerank(false)` skips the reranker, and `withGroupByDocument(true)` returns
one hit (the best chunk) per document, retrieving deeper when long documents would otherwise fill the page.

## Query rewriting

A query rewriter turns each query into a few more before searching: the words the documents are likely to
use, abbreviations spelled out, a compound question split in two. It also writes a short hypothetical
answer, which is searched as if it were a document (HyDE). Every rewrite adds its own lexical and semantic
lists to fusion, the original query is always searched too, and the reranker still scores against the
original. `needle-anthropic` does this with Claude:

```bash
export ANTHROPIC_API_KEY=...
needle query "pin the python version" --embedder onnx --rewriter anthropic \
       --rewrite-corpus "the documentation of uv, a Python package manager" --explain
```

```java
try (AnthropicQueryRewriter rewriter = AnthropicQueryRewriter.builder()   // claude-haiku-5-5, low effort
        .corpus("the documentation of uv, a Python package manager")      // optional, helps vocabulary
        // .model(AnthropicQueryRewriter.OPUS)                             // better rewrites, slower, pricier
        .build()) {
    Needle needle = Needle.builder().indexDir(dir).embedder(embedder).queryRewriter(rewriter).build();
}
```

Two models have been measured. The default is Claude Haiku 5.5; `--rewrite-model claude-opus-5-5` (or
`.model(AnthropicQueryRewriter.OPUS)`) switches to Claude Opus 5.5. On the uv docs set (35 queries, see
`docs/eval/`), HYBRID mode:

| | no rewriting | Haiku 5.5 (default) | Opus 5.5 |
|---|---|---|---|
| nDCG@10 | 0.828 | 0.937 | 0.970 |
| MRR@10 | 0.837 | 0.971 | 0.986 |
| recall@5 | 0.929 | 0.981 | 0.981 |
| rewriting time per query | - | ~2.5 s | ~3.9 s |
| price per million tokens (input / output) | - | $0.10 / $0.50 | $4 / $20 |

Both gains over no rewriting are clear (paired bootstrap 95% CI for nDCG@10: Haiku [+0.045, +0.182], Opus
[+0.065, +0.220]). Opus was better on 8 queries and Haiku on 2, but the set is too small to separate them
(Haiku - Opus nDCG@10 [-0.072, +0.006]). Pick Opus when rewrite quality matters more than cost and a
second of latency. Claude knows uv well, so expect smaller gains on documents it has never seen.

Either way it costs one API call per search, seconds rather than milliseconds, so it suits research-style
search rather than search-as-you-type. `--rewrite-queries` caps the extra queries (default 3) and
`--no-rewrite-hyde` drops the hypothetical answer. If a request is refused or cut off, the search uses the
original query alone (with Opus the API first retries a refusal on another model; Haiku has no such
fallback). API and network errors fail the search. `--explain` prints the rewrites, and `Hit.stageRanks`
names the list that found each hit (`lexical:r2`, `semantic:hyde`, ...).

`needle eval ... --rewriter anthropic` reports every mode with and without rewriting (`HYBRID`,
`HYBRID+rewrite`) on your own queries, so you can compare the two models on your data; it rewrites each
query once and reports that time separately from search latency. `SearchRequest.withRewrite(false)` skips
the rewriter for one request.

## Following links

Documentation pages answer questions together: one page mentions a feature and links to the page that
explains it. When an index records links (every index built from this release on), `withFollowLinks`
takes the pages the ten best candidates link to and fuses them in as one more ranked list. A link with an
anchor (`layout.md#the-lockfile`) lands on that section.

```java
needle.search(SearchRequest.of("pin the python version").withFollowLinks(true));
```

```bash
needle query "pin the python version" --links
needle eval queries.jsonl --links          # adds MODE+links columns
```

Links come from Markdown `[text](target)` links (HTML is converted to Markdown, so its links count too),
resolved against the linking document's path. External links, same-page anchors and images are ignored.
An index built before link data existed refuses `--links` with a message to re-index.

The linked list gets RRF weight 0.25 (`ReciprocalRankFusion.DEFAULT_WEIGHTS`): linked pages should join
the results, not displace what matched the query. At weight 1, HYBRID recall@1 on the single-page set fell
from 0.529 to 0.481. HYBRID with links, on both uv sets:

| HYBRID | multi-page set (29) | single-page set (35) |
|---|---|---|
| nDCG@10 | 0.788 -> 0.831, +0.044 [+0.010, +0.080], 11 better / 3 worse | 0.828 -> 0.888, +0.060 [+0.022, +0.106], 9 / 1 |
| MRR@10 | 0.874 -> 0.885, +0.011 [-0.017, +0.052], 1 / 1 | 0.837 -> 0.897, +0.060 [+0.010, +0.124], 4 / 1 |
| recall@5 | 0.845, unchanged | 0.929, unchanged |

Paired bootstrap 95% CIs. **The weight was chosen after measuring on these same sets, so read the gains as
optimistic** until another corpus confirms them. With a single retriever (LEXICAL or SEMANTIC) the effect
is mixed and not significant, and LEXICAL's recall@1 on the single-page set drops (0.538 -> 0.410): use
links with HYBRID. It costs 2-3 ms per query here.

## Context per hit

A hit's chunk is sized for ranking, not for reading: the answer often continues in the next chunk or
elsewhere in the section. `withContext` adds the surrounding text to each returned hit, read via
`Hit.text()`; ranking is unaffected.

```java
needle.search(SearchRequest.of("pin the python version")
        .withContext(HitContext.neighbours(1)));      // or HitContext.section(); .withMaxChars(2000)
```

```bash
needle query "pin the python version" --context neighbours        # --context-neighbours 2, --context-chars 2000
needle eval queries.jsonl --context section                         # adds MODE+context columns
```

`neighbours(n)` adds up to n chunks before and after; `section()` adds the chunks that share the hit's
Markdown heading path or sit under it (plain text falls back to one neighbour). Both stop at
`maxChars` per hit (default 4000), nearest text first, and drop what consecutive chunks repeat (a shared
heading path, a chunker's overlap).

On the multi-page uv set (29 queries, HYBRID), `answer@5` goes from 0.486 to:

| context | text returned (`chars@5`) | `answer@5` | difference, paired bootstrap 95% CI | queries better / worse |
|---|---|---|---|---|
| none | 3,681 | 0.486 | | |
| `section()` | 7,696 | 0.672 | +0.187 [+0.092, +0.299] | 12 / 0 |
| `neighbours(1)` | 9,177 | 0.704 | +0.218 [+0.115, +0.339] | 13 / 0 |
| `neighbours(2)` | 14,436 | 0.759 | +0.273 [+0.164, +0.397] | 16 / 0 |

Recall and nDCG are unchanged by construction (context is added after ranking). At equal text the two modes are
about even (`neighbours(1)` capped at 2,000 characters returns 7,917 characters for 0.684, against
`section()`'s 7,696 for 0.672), so choose by how much text the reader can take. It costs about 4 ms per query here.

## Deep search

For questions whose answer is spread over several pages, `DeepSearch` (in `needle-core`, with a policy
from `needle-anthropic`) searches, lets Claude judge what was found, and searches again for what is
missing: up to 3 rounds, each one API call. Claude keeps the passages that help answer the question, and
those lead the results, most useful first; everything else found follows in fused order.

```bash
export ANTHROPIC_API_KEY=...
needle query "how do I make CI builds reproducible and fast" --embedder onnx --deep --explain
needle eval queries.jsonl --embedder onnx --modes HYBRID --deep      # adds MODE+deep columns
```

```java
try (AnthropicAgentPolicy policy = AnthropicAgentPolicy.builder()        // claude-haiku-5-5, low effort
        .corpus("the documentation of uv, a Python package manager")     // optional, helps follow-up queries
        // .model(AnthropicAgentPolicy.OPUS)                              // judged no better here, slower
        .build()) {
    DeepSearch deep = new DeepSearch(needle, policy, DeepSearch.Budget.DEFAULT);  // 3 rounds, 60 s
    SearchResult result = deep.search(SearchRequest.of(question).withFollowLinks(true));
}
```

Every search in it is an ordinary search with the request's settings (mode, filters, links, reranking,
grouping); `withContext` is applied once, to the final hits. `--explain` prints each round's judgement and
follow-up queries; a kept hit has a `kept` entry in `Hit.stageRanks`. `--deep-rounds` caps the rounds,
`--deep-model claude-opus-5-5` switches model. In `eval`, `+context+deep` columns reuse the judgements of
the matching `+deep` column, so the two differ only in the text returned. A refused or cut-off judgement ends the search with what it
has found; API and network errors fail it.

On the uv sets, HYBRID with Haiku 5.5 (paired bootstrap 95% CIs, queries better / worse; multi-page from
the released code, single-page from a build that differed only in the trace and in stopping when every
follow-up query was a repeat):

| | multi-page set (29) | single-page set (35) |
|---|---|---|
| nDCG@10 | 0.788 -> 0.917, +0.129 [+0.061, +0.206], 19 / 3 | 0.828 -> 0.960, +0.132 [+0.056, +0.208], 17 / 2 |
| `answer@10` | 0.486 -> 0.713, +0.227 [+0.112, +0.351], 13 / 1 | - |
| recall@10 | 0.917 -> 0.957, +0.040 [+0.000, +0.086], 3 / 0 | 0.976 -> 0.990, +0.014 [+0.000, +0.043], 1 / 0 |
| API calls per query | 1.9 | 1.7 |
| latency p50 / p95 | 3.4 s / 6.4 s (fast path: 5 ms) | 3.5 s / 5.7 s |

LLM judgements vary from run to run: three runs on the multi-page set gave nDCG@10 0.942, 0.933 and 0.917
and `answer@10` 0.675, 0.739 and 0.713 (the table shows the last). The text returned stays the same size
(`chars@10` 7,300 against 7,218), so the answer gain is better passages, not more text. Where it comes
from, on the multi-page set (first run):

- **Judging alone** (`--deep-rounds 1`, Claude reorders the first search) gives nDCG@10 0.861 (+0.073
  [+0.016, +0.128] over HYBRID) and leaves `answer@10` at 0.486. **The follow-up searches** add the rest
  (+0.081 [+0.025, +0.150] nDCG@10, +0.190 `answer@10`): they find the pages the first search missed.
  The local cross-encoder (`--reranker onnx`) scored 0.752 (-0.036 [-0.110, +0.034]).
- **With `--links`** too: nDCG@10 0.953, `answer@10` 0.750 (+0.075 [+0.011, +0.161] over deep alone).
- **Opus 5.5** judged no better: nDCG@10 0.944 (+0.002 [-0.032, +0.044] over Haiku) and 0.956 on the
  single-page set (-0.003 [-0.043, +0.033]), at p50 4.7 s.

Caveats: small sets, labelled by the author with an LLM's help; Claude knows uv, though it is told to judge
from the passages alone; one corpus. Seconds per query and an API call per round make this an opt-in for
research-style questions, not the default path.

### Auto: deep only when the fast result looks unsure

`--auto` (`DeepSearch.searchAuto`) runs the fast search and escalates to a deep search only when the
keyword and the vector search, each on its own, disagree on the top document: two extra one-document
searches, a few milliseconds. It needs HYBRID.

```bash
needle query "pin the python version" --embedder onnx --auto --explain   # trace starts auto:fast or auto:deep
needle eval queries.jsonl --embedder onnx --modes HYBRID --deep --auto   # HYBRID+deep and HYBRID+auto side by side
```

The rule was picked on the single-page set: four signals (overlap of the two top fives, agreement on the
top page, the fused score margin, how high both searches rank the fused top page) and 14 thresholds,
choosing the one that kept most of deep search's nDCG@10 while escalating at most half the queries. The
multi-page set was held out to measure it. HYBRID, Haiku 5.5, paired bootstrap 95% CIs. On the
multi-page set, quality comes from a run of `--deep --auto` together, where escalated queries reuse the deep
column's judgements, so auto and deep differ only in which queries went deep; calls and latency come from
a separate `--auto` run, which scored nDCG@10 0.934 and `answer@10` 0.675 (judge variance between runs):

| | single-page (35, rule chosen here) | multi-page (29, held out) |
|---|---|---|
| queries escalated | 12 (34%) | 21 (72%) |
| nDCG@10, fast -> auto | 0.828 -> 0.921, +0.093 [+0.032, +0.165], 9 / 1 | 0.788 -> 0.907, +0.120 [+0.056, +0.194], 15 / 2 |
| `answer@10`, fast -> auto | - | 0.486 -> 0.606, +0.121 [+0.029, +0.227], 7 / 1 |
| auto against always-deep | nDCG@10 -0.039 [-0.084, +0.006], 2 / 10 (separate runs) | nDCG@10 -0.017 [-0.042, +0.002], `answer@10` -0.034 [-0.086, +0.000] |
| API calls per query | 0.66 (deep: 1.7) | 1.45 (deep: 1.8) |
| latency p50 / p95 | 9 ms / 5.2 s | 3.4 s / 5.9 s |

Read it as a rule that spends the LLM where the query is hard: simple lookups mostly stay on the fast path,
multi-page questions mostly go deep. Within the multi-page set it picks only a little better than chance
(simulated on the deep-search run above: escalating a random 21 of the 29 gives nDCG@10 0.881, the rule
0.903),
so its value is in the rate, not in finding the few hard queries among hard ones.

## HTTP API

`needle serve` serves an index as JSON over HTTP for other languages (the Python client uses it). The full
reference is [docs/api.md](docs/api.md).

```bash
needle serve -i ./my-index --embedder onnx                  # read-only, http://127.0.0.1:7700
curl -s localhost:7700/v1/search -d '{"query": "pin the python version", "top_k": 3}'
needle serve -i ./my-index --embedder onnx --writable        # also PUT/DELETE /v1/document?id=...
```

Read-only by default, and a read-only server sees what `needle index` adds while it runs. It binds to
127.0.0.1; `--host 0.0.0.0` needs `--token` (or `NEEDLE_TOKEN`), after which every request needs
`Authorization: Bearer <token>`. `--reranker`, `--rewriter` and `--deep` work as for `needle query`; clients
choose per request (`rerank`, `rewrite`, `depth`). Mistakes come back as `{"error": "..."}` with a 4xx status
and a message that says what to change, including unknown fields. From Java: `NeedleHttpServer.builder(needle)
.port(7700).start()` in `needle-server`.

## Python client

`clients/python` (`needle-search`) talks to `needle serve`, or starts one from the jar for you:

```python
from needle_search import Needle          # pip install ./clients/python; Java 21+ and NEEDLE_JAR for .local

with Needle.local("./my-index") as needle:
    for hit in needle.search("pin the python version", top_k=3, context="neighbours"):
        print(hit.document, hit.content[:200])
```

Typed results, sync and asyncio clients, and the server's error messages as `NeedleError`. See
[clients/python/README.md](clients/python/README.md). Not on PyPI yet.

## Spring Boot

`needle-spring-boot-starter` (Spring Boot 4) gives an application a `Needle` bean from `needle.*`
properties:

```xml
<dependency>
  <groupId>dev.needle</groupId>
  <artifactId>needle-spring-boot-starter</artifactId>
  <version>0.1.0-SNAPSHOT</version>
</dependency>
<dependency>                                   <!-- optional: semantic search in-process -->
  <groupId>dev.needle</groupId>
  <artifactId>needle-onnx</artifactId>
  <version>0.1.0-SNAPSHOT</version>
</dependency>
```

```yaml
needle:
  index-dir: ./needle-index
  sources: [./docs]          # indexed at startup, updated by path on every start (ids are paths
                             # within a source; overlapping sources, or two with the same path, are refused)
  embedder: auto             # onnx when needle-onnx is present, else keyword search; or none, openai, hashing
  reranker: none             # or onnx
```

```java
@Service
class Docs {
    private final Needle needle;
    Docs(Needle needle) { this.needle = needle; }

    List<Hit> find(String question) {
        return needle.search(SearchRequest.of(question).withTopK(5)).hits();
    }
}
```

Your own `Embedder`, `Reranker`, `Chunker` or `QueryRewriter` bean replaces the configured one, and an
`AgentPolicy` bean (e.g. `AnthropicAgentPolicy`) adds a `DeepSearch` bean. With `spring-boot-health` on
the classpath there is a `needle` health indicator (documents, chunks, semantic). A setting that needs a
module you have not added (`needle.embedder=onnx` without `needle-onnx`) fails at startup with the
dependency to add, and so does a setting that would have no effect (`needle.onnx.model` when ONNX is not
used, `needle.openai.*` without `embedder: openai`, `needle.embedder` next to your own `Embedder` bean,
`needle.index-dir` and the like next to your own `Needle` bean). IDE completion covers every `needle.*` property. Not on Maven Central yet: `./mvnw
install` puts it in your local repository.

## MCP server (for agents)

`needle mcp` serves an index to MCP clients (Claude Code, Claude Desktop, other agents) over stdio, with
two read-only tools: `search` (query, `top_k`, `mode`, `filters`, `follow_links`, `context`,
`one_per_document`) and `read_document` (a whole document by the id `search` returned).

```bash
# Claude Code
claude mcp add needle -- java -jar /path/to/needle.jar mcp -i /path/to/index --embedder onnx \
       --describe "the uv documentation"
```

```json
{ "mcpServers": { "needle": { "command": "java",
    "args": ["-jar", "/path/to/needle.jar", "mcp", "-i", "/path/to/index", "--embedder", "onnx"] } } }
```

The index is opened read-only, so `needle index` can keep updating it; documents indexed while the server
runs become searchable without a restart. `--describe` tells the agent what the index holds, so it knows
when to search. With `--deep` (and `ANTHROPIC_API_KEY`), `search` also takes `depth`: `deep` or `auto`
([Deep search](#deep-search)), chosen by the agent per call. The embedder must be the one that built the
index, as for `needle query`. A bad argument or a failed call comes back to the agent as a tool error;
the session goes on. Library use: `new NeedleMcpServer(needle, deepSearchOrNull, version,
instructions).serve(in, out)` from `needle-mcp`.

## Measuring quality

Label some queries with the documents that should answer them (document id = the path `needle query` prints),
then compare modes on your own data:

```jsonl
{"id": "q1", "query": "rotate api keys", "relevant": ["security/keys.md"]}
{"id": "q2", "query": "ERR_4521", "relevant": {"runbooks/disk.md": 2, "faq.md": 1}}
{"id": "q3", "query": "fail CI if the lockfile is stale", "relevant": ["ci.md"], "answers": ["uv sync --locked"]}
```

`answers` is optional: short phrases from the passages that answer the query. When present, `answer@k`
reports the share of them found within a single one of the top k results (ignoring case, whitespace,
Markdown markers and link targets), which shows whether results carry the answer rather than only pointing
at the right document. It is averaged over the queries that have answers. Results are one chunk per
document, so the reachable maximum is usually below 1.0 (see `docs/eval/README.md`).

```bash
needle eval queries.jsonl --show-misses --json report.json   # use the same embedder flags as `index`
```

This prints recall@k, nDCG@k, MRR@k and p50/p95 latency side by side for LEXICAL, plus SEMANTIC and HYBRID
when the index has vectors (modes that cannot really run are refused rather than silently falling back).
Labels are checked against the index first, so a wrong path fails loudly instead of scoring 0. Latency is
measured on a normal top-k query after a per-mode warm-up (`--warmup`, default 1) and excludes query
embedding, which is done once per query up front and reported separately.
Judgments are per document (chunk hits are collapsed to their document). From Java, `Evaluator.run(label,
needle::search, queries, mode)` works with any search function. Use it before and after every change.
A handful of queries is a smoke test; tens to hundreds of realistic queries are needed to trust differences.

## Modules

`needle-api` (model + SPIs) · `needle-core` (Lucene index, RRF, chunkers, `Needle` facade) ·
`needle-ingest` (sources, HTML conversion, the `FileParser` hook) · `needle-embed` (embedders, remote
reranker) · `needle-onnx` (in-process ONNX embedding and reranking; optional, and the only module with a
native dependency) · `needle-tika` (PDF and Office parsing; optional, large) · `needle-anthropic` (query
rewriting and deep-search judgements with Claude; optional, needs an API key) · `needle-mcp` (MCP server
over stdio; optional) · `needle-server` (JSON over HTTP, JDK server; optional) · `needle-spring-boot-starter`
(Spring Boot 4 auto-configuration; optional) · `needle-eval` (metrics and evaluator) · `needle-cli`.

## Limits

- Vectors up to 1024 dimensions (Lucene HNSW limit).
- An index only works with the embedder that built it. It records the embedder's fingerprint (model, vector
  size, prefixes) and refuses a different one, so switching models means re-indexing into a fresh
  directory. A custom `Embedder` should override `fingerprint()` to get this check; indexes built before
  this check existed are checked on vector size only.
- Chunk sizes are in characters, not tokens.
- No OCR: scanned PDFs without a text layer are skipped. Tika parses in-process; a parse that ignores
  interruption keeps running on a daemon thread after its timeout.
- `needle-onnx` pins ONNX Runtime 1.23.0, the last release with Intel macOS (`osx-x64`) native
  libraries. CI also runs the current release on Linux, so the pin stays a packaging choice.

## License

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE). The CLI jar bundles third-party libraries
under their own (compatible) licenses; `META-INF/THIRD-PARTY.txt` in the jar lists them, and the build fails
if a forbidden one appears. The embedding and reranking models are downloaded on first use, not distributed
with Needle, and keep their own licenses (bge-small-en-v1.5: MIT; ms-marco-MiniLM-L6-v2: Apache 2.0).
