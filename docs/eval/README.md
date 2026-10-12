# Evaluation sets

Labelled queries for `needle eval`. Each line is `{"id", "query", "relevant": {doc id: grade}}`; grade 2
marks the page that answers the query, grade 1 a page that also answers it.

## `uv-docs-0.8.0.jsonl`

35 queries over the documentation of [uv](https://github.com/astral-sh/uv) at tag `0.8.0` (commit
`0b23572941e271086485227f7c2b5c440062660f`): the 63 Markdown pages under `docs/`, excluding the two
generated reference pages `reference/cli.md` and `reference/settings.md`. Document ids are paths
relative to `docs/`.

Used to compare chunkers in M2 (4a) and query rewriting in M2 (4c). The queries were written and labelled before any run, by the author
of the chunker being measured, paraphrasing section content rather than copying headings. Treat results
on it as a sanity check, not a benchmark.

To reproduce:

```bash
git clone --depth 1 --branch 0.8.0 https://github.com/astral-sh/uv.git /tmp/uv
# only the Markdown pages, without the two generated references
(cd /tmp/uv/docs && find . -name '*.md' ! -path ./reference/cli.md ! -path ./reference/settings.md \
    -exec install -D {} /tmp/uv-corpus/{} \;)
export NEEDLE_ONNX_THREADS=2   # optional: keeps a laptop cool
for c in recursive auto; do
  needle index /tmp/uv-corpus -i /tmp/uv-idx-$c --embedder onnx --chunker $c
  needle eval docs/eval/uv-docs-0.8.0.jsonl -i /tmp/uv-idx-$c --embedder onnx
done
```

(`install -D` is GNU coreutils; on macOS use `rsync -a --include='*/' --include='*.md' --exclude='*'` and
then delete the two reference pages.)

For query rewriting (M2 (4c)), with `ANTHROPIC_API_KEY` set (about 35 API calls per run):

```bash
needle eval docs/eval/uv-docs-0.8.0.jsonl -i /tmp/uv-idx-auto --embedder onnx --rewriter anthropic \
    --rewrite-corpus "the documentation of uv, a Python package and project manager"
```

This uses the default Claude Haiku 5.5; add `--rewrite-model claude-opus-5-5` for Opus 5.5. Rewrites are
sampled, so repeated runs differ slightly.

## `uv-docs-0.8.0-multipage.jsonl`

29 queries over the same corpus whose answers need more than one page, for M3 (graph). 19 are
*multi-page* (the answer is split across two or three pages; every one has at least two grade-2 pages)
and 10 are *cross-reference* (the wording matches one page, but the answer is on a page it links to).
In 25 of them an essential page links to another. Each query also lists `answers`: phrases copied from
the answering passages, every one checked to occur on a listed page and on no other page in the corpus,
so `answer@k` measures whether results carry the answer text. The extra fields `type`, `linked` and `why`
(which part of the answer is on which page) are for reviewers; `needle eval` ignores them.

Written and labelled before any M3 code, by the same author as the code being measured, drafted with an
LLM reading the pages and then checked by hand. Not duplicating the single-page set.

Baseline (`needle eval docs/eval/uv-docs-0.8.0-multipage.jsonl -i /tmp/uv-idx-auto --embedder onnx`),
HYBRID: recall@5 0.845, recall@10 0.917, nDCG@10 0.788, answer@5 0.486, answer@10 0.486; all essential
pages in the top 5 for 24 of 29 queries. Pages are mostly found; the returned passages mostly do not
contain the answer.

`answer@k` cannot reach 1.0 while a search returns one chunk per page: some answers sit in different
sections of one page. With the default (`auto`) chunker, the best achievable score, choosing the best chunk
of every relevant page, is **0.871**; 11 queries are capped below 1 (m10 and m14 at 0.50). Read HYBRID's
0.486 against that ceiling, not against 1.0. Returning more context per hit (M3) raises the ceiling itself.
