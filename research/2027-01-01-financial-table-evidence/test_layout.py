import unittest
from layout import Page,baseline,layout,row_signature,table_runs

SAMPLE="""Consolidated financial statements
(In millions, except per share)
                             2024         2023
Net sales                    1,230        1,100
Cost of sales                 (810)        (740)
Operating income               420          360
Taxes                         (100)         (90)
Net income                     320          270

Certain amounts reflect prior-period restatements.
"""
class LayoutTests(unittest.TestCase):
    def test_table_and_provenance(self):
        p=Page(SAMPLE,7); bs=layout(p)
        tables=[b for b in bs if b["kind"]=="table"]
        self.assertEqual(len(tables),2)
        self.assertIn("2024",tables[-1]["text"])
        self.assertIn("(100)",tables[-1]["text"])
        self.assertIn("Net income",tables[-1]["text"])
        self.assertIn("In millions",tables[-1]["text"])
        for b in bs:
            self.assertEqual(b["text"],"\n".join(p.piece(a,z) for _,a,z in b["ranges"]))
    def test_prose_not_table(self):
        p=Page("Three people attended 2024 events.\nSales were strong in 2023.",0)
        self.assertFalse(table_runs(p))
        self.assertEqual([x["text"] for x in baseline(p)],[x["text"] for x in layout(p)])
    def test_negative_and_missing_cells(self):
        self.assertIsNotNone(row_signature("Loss     (1,230)       —"))
        self.assertIsNone(row_signature("Market expansion       revenue grew in two regions"))
    def test_exact_unique(self):
        p=Page(SAMPLE,3)
        r=p.exact("Net income 320 270")
        self.assertEqual(p.piece(r[1],r[2]).split(),["Net","income","320","270"])
        self.assertIsNone(p.exact("9999"))
        self.assertIsNone(Page("one two one two",0).exact("one two"))
    def test_oversized_rows_preserved(self):
        p=Page("Header 2024 2023\n"+"word "*230+"   123   345\nNext"+" "*1150+"234   456\n",0)
        for method in (baseline,layout):
            words={i for b in method(p) for _,a,z in b["ranges"] for i in range(a,z)}
            self.assertEqual(words,set(range(len(p.words))))
    def test_two_tables_and_headers(self):
        p=Page(SAMPLE+"\nOther data\nIn thousands\nA        10     20\nB        15     25\n",0)
        self.assertEqual(len(table_runs(p)),2)
        self.assertTrue(any("In thousands" in b["text"] and b["kind"]=="table" for b in layout(p)))
if __name__=="__main__":unittest.main()
