#!/usr/bin/env python3
"""Convert a BEIR-format dataset into a directory Needle can index and evaluate.

BEIR layout (https://github.com/beir-cellar/beir):
    <beir_dir>/corpus.jsonl        {"_id": "...", "title": "...", "text": "..."}
    <beir_dir>/queries.jsonl       {"_id": "...", "text": "..."}
    <beir_dir>/qrels/<split>.tsv   query-id <TAB> corpus-id <TAB> score   (header row)

Output:
    <out_dir>/docs/<id>.txt        one file per document: title, blank line, text
    <out_dir>/queries.jsonl        {"id": ..., "query": ..., "relevant": {"<id>.txt": grade}}

Then:
    needle index <out_dir>/docs -i <out_dir>/idx
    needle eval  <out_dir>/queries.jsonl -i <out_dir>/idx --warmup 1 --show-misses

Standard library only. Document ids are made filesystem-safe; the same mapping is used for the
judgments, so relevance labels stay correct.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def doc_name(corpus_id: str) -> str:
    return _UNSAFE.sub("_", corpus_id) + ".txt"


def convert(beir_dir: Path, out_dir: Path, split: str) -> tuple[int, int]:
    qrels_file = beir_dir / "qrels" / f"{split}.tsv"
    for required in (beir_dir / "corpus.jsonl", beir_dir / "queries.jsonl", qrels_file):
        if not required.is_file():
            sys.exit(f"missing {required} - is {beir_dir} an unpacked BEIR dataset?")

    docs_dir = out_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}
    n_docs = 0
    with open(beir_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            name = doc_name(str(d["_id"]))
            if name in seen and seen[name] != str(d["_id"]):
                sys.exit(f"ids {seen[name]!r} and {d['_id']!r} both map to {name}")
            seen[name] = str(d["_id"])
            title = (d.get("title") or "").strip()
            text = (d.get("text") or "").strip()
            (docs_dir / name).write_text(f"{title}\n\n{text}" if title else text, encoding="utf-8")
            n_docs += 1

    judgments: dict[str, dict[str, int]] = {}
    with open(qrels_file, encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        next(rows, None)  # header
        for row in rows:
            if len(row) < 3:
                continue
            qid, cid, score = row[0], row[1], int(float(row[2]))
            if score > 0 and doc_name(cid) in seen:
                judgments.setdefault(qid, {})[doc_name(cid)] = score

    n_queries = 0
    with open(beir_dir / "queries.jsonl", encoding="utf-8") as f, \
            open(out_dir / "queries.jsonl", "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            relevant = judgments.get(str(q["_id"]))
            if relevant:  # queries without judgments for this split are not evaluable
                out.write(json.dumps({"id": str(q["_id"]), "query": q["text"], "relevant": relevant},
                                     ensure_ascii=False) + "\n")
                n_queries += 1
    return n_docs, n_queries


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("beir_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--split", default="test", help="qrels split to use (default: test)")
    args = p.parse_args()
    n_docs, n_queries = convert(args.beir_dir, args.out_dir, args.split)
    print(f"wrote {n_docs} documents and {n_queries} judged queries to {args.out_dir}")


if __name__ == "__main__":
    main()
