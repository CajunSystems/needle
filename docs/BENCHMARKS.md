# Benchmarking Needle on a public corpus

Quality claims about retrieval are only worth anything on labelled data. `needle eval` measures
recall, nDCG and MRR; this page shows how to get a realistic corpus to run it on.

## Recommended datasets (BEIR)

[BEIR](https://github.com/beir-cellar/beir) is a standard retrieval benchmark. Start small:

| Dataset | Documents | Test queries | Why |
|---|---|---|---|
| SciFact | ~5k | ~300 | Fast to index; claim-to-abstract matching, rewards semantic matching |
| NFCorpus | ~3.6k | ~320 | Graded relevance (0-2), exercises nDCG |
| FiQA | ~57k | ~650 | Larger; closer to a real index size |

Dataset licences vary and several BEIR datasets are non-commercial. **Check the licence before use
and do not commit the data to this repository** (`.gitignore` has `bench/` for this).

## Steps

```bash
# 1. Download and unzip a BEIR dataset so you have corpus.jsonl, queries.jsonl, qrels/test.tsv
#    (see the BEIR README for download links; e.g. the dataset zips or the Hugging Face "BeIR" mirrors)

# 2. Convert to Needle's format (standard-library Python, no install)
python3 scripts/beir_to_needle.py path/to/scifact bench/scifact

# 3. Index and evaluate
mvn package
alias needle='java --enable-native-access=ALL-UNNAMED -jar needle-cli/target/needle.jar'
needle index bench/scifact/docs -i bench/scifact/idx $EMBED_FLAGS
needle eval  bench/scifact/queries.jsonl -i bench/scifact/idx $EMBED_FLAGS --warmup 1 --show-misses
```

`$EMBED_FLAGS` must be identical for both commands, e.g.
`--embedder openai --embed-url http://localhost:11434/v1 --embed-model nomic-embed-text --embed-dims 768`.

## Reading the results honestly

- **The default `hashing` embedder only captures word overlap**, so its SEMANTIC and HYBRID numbers say
  nothing about semantic search. Use a real embedding model for any semantic or hybrid conclusion.
- Short documents (abstracts) fit in one chunk, so these datasets do not exercise the chunker. Judge
  chunking changes on a long-document corpus.
- Compare configurations on the same index and queries, change one thing at a time, and treat
  differences of a point or two on a few hundred queries as noise until shown otherwise.
- BEIR judgments are sparse (unjudged documents count as non-relevant), so absolute scores are
  conservative; use them to compare configurations, not as absolute quality.
- Published BEIR numbers are for specific models, tokenisation and settings; do not expect to match
  them exactly.
