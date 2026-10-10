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
