import unittest
from sources import chunks, match, bio
from test_handoff import fixture
from prepare_contractnli import convert


class Sources(unittest.TestCase):
    def test_boundary(self):
        parts = chunks("x " * 219 + "left right", "1")
        self.assertEqual(match(parts, "LEFT   right"), ["1:0", "1:1"])
        self.assertFalse(match(parts, "x"))
        self.assertFalse(match(parts, "missing"))

    def test_component(self):
        def q(ids):
            return dict(
                documents=ids,
                body="test?",
                type="factoid",
                snippets=[dict(document=i, text=i) for i in ids],
            )

        qs = [q("a".split()), q(["b"]), q(["a", "b"]), q(["c"]), q(["d"])]
        rows, c = bio(qs, dict(a="a", b="b", c="c"), dict(x="x", y="y", z="z"))
        self.assertEqual(c["missing_articles"], 1)
        self.assertEqual(sorted(len(r["queries"]) for r in rows), [1, 3])
        self.assertEqual(len({m["text"] for r in rows for m in r["messages"]}), 5)
        with self.assertRaises(ValueError):
            bio(qs, dict(a="a"), dict(a="a"))

    def test_blank_gold(self):
        data = fixture()
        d = data["documents"][0]
        i = next(i for i, c in enumerate(d["text"]) if c.isspace())
        d["spans"][0] = [i, i + 1]
        row = next(convert(data, "dev"))
        self.assertFalse(any(m["id"] == "0" for m in row["messages"]))
        self.assertTrue(all("0" not in q["gold"] for q in row["queries"]))

    def test_finance_sample(self):
        import tempfile, json
        from pathlib import Path
        from sources import finance

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = [
                dict(doc_name=str(i), company=str(i), doc_period=2022)
                for i in range(32)
            ]
            qs = []
            for i in range(150):
                d = docs[i % 32]
                name = d["doc_name"]
                (root / (name + ".txt")).write_text("unrelated page\fexample table")
                (root / (name + ".pdf")).write_bytes(b"fixture")
                e = dict(
                    doc_name=name,
                    evidence_page_num=1,
                    evidence_text_full_page="example table",
                    evidence_text="example" if i < 32 else "unmatched",
                )
                qs.append(dict(**d, evidence=[e], question_reasoning=None, question="When?", answer="2022"))
            for file, records in [("document_information", docs), ("open_source", qs)]:
                (root / (file + ".jsonl")).write_text(
                    "".join(json.dumps(r) + "\n" for r in records)
                )
            m = finance(root)
            self.assertEqual(m["test"]["counts"]["mapped"], 8)
            self.assertGreater(m["test"]["counts"]["page_only"], 0)
            row = json.loads((root / "finance-test.jsonl").read_text().splitlines()[0])
            self.assertEqual(len(row["messages"]), 2)
            self.assertEqual(row["queries"][0]["gold"], ["1:0"])
            self.assertFalse(row["queries"][1]["gold"])
