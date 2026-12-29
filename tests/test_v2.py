"""V2 fixtures, strict amount parser and ranking leakage regression tests."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from visual_benchmark import amount, extract_ocr, record, summarize, bank_cases
from vlm_benchmark import donut_total, check_model_task
from finqa_retrieval import candidates, matrix

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


class TestVisual(unittest.TestCase):
    def test_money_normalization(self):
        self.assertEqual(amount("$1,200.50", "bank"), "1200.5")
        self.assertEqual(amount("Rp 60.000", "cord"), "60000")
        self.assertEqual(amount("60,25", "cord"), "60.25")
        self.assertIsNone(amount("total is 10", "bank"))
        self.assertIsNone(amount("12,34", "bank"))

    def test_conflicting_amounts_abstain(self):
        self.assertIsNone(extract_ocr("Ending Balance 200.00\nClosing Balance 300.00", "bank"))
        self.assertEqual(extract_ocr("Opening Balance 42.00\nClosing Balance 12.34", "bank"), "12.34")

    def test_cord_label_guard(self):
        self.assertEqual(extract_ocr("Sub total 30000\nGrand total 40000", "cord"), "40000")
        self.assertIsNone(extract_ocr("Subtotal 30000\nTax 40000", "cord"))

    def test_donut_parser(self):
        self.assertEqual(donut_total("<s_total_price>3,000</s_total_price>"), "3000")
        self.assertIsNone(donut_total("<s_total_price>3</s_total_price><s_total_price>4</s_total_price>"))
        self.assertIsNone(donut_total("No tagged amount"))

    def test_specialized_scope(self):
        with self.assertRaises(ValueError):
            check_model_task("donut", "bank")
        check_model_task("smol2b", "bank")

    @unittest.skipUnless((FONT_DIR/"DejaVuSans.ttf").is_file(), "Fixture font unavailable")
    def test_fixed_heldout_layouts(self):
        rows = list(bank_cases(FONT_DIR))
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({r["id"] for r in rows}), 48)
        self.assertEqual(len({r["layout"] for r in rows}), 4)
        self.assertTrue(all(r["gold"] is not None for r in rows))

    def test_outcome_flags_no_plaintext(self):
        c = {"id":"fixture", "dataset":"bank", "layout":"footer_box", "gold":"34.5"}
        r = record(c, "clean", "mock", "34.5", False, .1)
        r.pop("_prediction")
        self.assertTrue(r["correct"])
        self.assertNotIn("gold", r)
        self.assertNotIn("prediction", r)
        self.assertEqual(summarize([r])[0]["wrong"], 0)


class TestFinQA(unittest.TestCase):
    def test_no_gold_feature_dependency(self):
        d = {"pre_text":["net profit is 10"], "post_text":["credit balance 11"],
             "table":[["", "year 2026"],["profit","12"]],
             "qa":{"question":"what is net profit?","gold_inds":{"text_0":"leak"}}}
        ids = [x[0] for x in candidates(d)]
        self.assertEqual(ids, ["text_0","text_1","table_0","table_1"])
        _, x = matrix(d)
        d["qa"]["gold_inds"] = {"table_1":"different annotation"}
        d["qa"]["answer"] = "9999"
        d["table_retrieved_all"] = [{"gold":"leak"}]
        _, changed = matrix(d)
        self.assertTrue((x == changed).all())


if __name__ == "__main__":
    unittest.main()
