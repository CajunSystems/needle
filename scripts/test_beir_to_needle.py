import json
import tempfile
import unittest
from pathlib import Path

import beir_to_needle as b


class ConvertTest(unittest.TestCase):
    def make_beir(self, root: Path):
        (root / "qrels").mkdir()
        (root / "corpus.jsonl").write_text(
            '{"_id": "d1", "title": "Titled", "text": "body one"}\n'
            '{"_id": "MED/2", "title": "", "text": "body two"}\n'
            '{"_id": "d3", "title": "T", "text": "body three"}\n', encoding="utf-8")
        (root / "queries.jsonl").write_text(
            '{"_id": "q1", "text": "first query"}\n'
            '{"_id": "q2", "text": "unjudged query"}\n'
            '{"_id": "q3", "text": "only zero grades"}\n', encoding="utf-8")
        (root / "qrels" / "test.tsv").write_text(
            "query-id\tcorpus-id\tscore\n"
            "q1\td1\t2\nq1\tMED/2\t1\nq1\td3\t0\nq3\td3\t0\nq1\tmissing\t1\n", encoding="utf-8")

    def test_converts_documents_and_judgments(self):
        with tempfile.TemporaryDirectory() as tmp:
            beir, out = Path(tmp, "beir"), Path(tmp, "out")
            beir.mkdir()
            self.make_beir(beir)

            n_docs, n_queries = b.convert(beir, out, "test")

            self.assertEqual((3, 1), (n_docs, n_queries))
            self.assertEqual("Titled\n\nbody one", (out / "docs" / "d1.txt").read_text(encoding="utf-8"))
            self.assertEqual("body two", (out / "docs" / "MED_2.txt").read_text(encoding="utf-8"))
            lines = (out / "queries.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(1, len(lines))
            q = json.loads(lines[0])
            self.assertEqual({"id": "q1", "query": "first query",
                              "relevant": {"d1.txt": 2, "MED_2.txt": 1}}, q)

    def test_missing_files_exit_with_a_clear_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as e:
                b.convert(Path(tmp), Path(tmp, "out"), "test")
            self.assertIn("unpacked BEIR dataset", str(e.exception))


if __name__ == "__main__":
    unittest.main()
