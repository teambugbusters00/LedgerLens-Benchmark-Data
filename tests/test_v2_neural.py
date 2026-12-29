"""Neural OCR geometry, signed numeric scoring, and checkpoint preflight."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from rapidocr_benchmark import box_extract
from treasury_ocr import numbers,score,chosen_pages
from paddle_vlm_benchmark import check_local_model


class TestNeural(unittest.TestCase):
    def test_same_row_binding(self):
        rows=[(10,10,120,25,"Closing Balance"),(140,10,220,25,"$1,200.50"),
              (10,100,100,115,"Opening Balance"),(140,100,220,115,"$2,000.00")]
        self.assertEqual(box_extract(rows,"bank"),"1200.5")

    def test_wrapped_label(self):
        rows=[(10,10,110,25,"Balance carried"),(10,30,110,45,"forward"),
              (10,55,100,70,"$950.20")]
        self.assertEqual(box_extract(rows,"bank"),"950.2")

    def test_ambiguous_nearby_values(self):
        rows=[(10,10,110,25,"Closing Balance"),(140,10,220,25,"$120.00"),
              (10,30,100,45,"$140.00")]
        self.assertIsNone(box_extract(rows,"bank"))

    def test_signed_number_multiset(self):
        gold=numbers("12,345 (20) −45 $6.35 6.35")
        pred=numbers("12345 -20 45 6.35")
        self.assertEqual(score(gold,pred),
                         {"reference_numeric_tokens":5,"predicted_numeric_tokens":4,"matched":3})

    def test_fixed_report_page_selection(self):
        pages=chosen_pages(32)
        self.assertEqual(len(set(pages)),10)
        self.assertEqual(pages[0],2)
        self.assertEqual(pages[-1],31)

    def test_missing_checkpoint_fail_closed(self):
        with self.assertRaises(ValueError):
            check_local_model(Path(__file__).parent/"不存在-checkpoint")


if __name__=="__main__":
    unittest.main()
