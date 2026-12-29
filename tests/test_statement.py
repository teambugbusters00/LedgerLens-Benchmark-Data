import unittest
from pathlib import Path
from ledgerlens.statement import extract,decimal_text
from decimal import Decimal

ROOT=Path(__file__).resolve().parents[1]/'datasets'/'bankstatemently'
class StatementTests(unittest.TestCase):
    def test_money_locales(self):
        self.assertEqual(decimal_text('1 895,80',','),Decimal('1895.80'))
        self.assertEqual(decimal_text('1,902.69','.'),Decimal('1902.69'))
        self.assertIsNone(decimal_text('12,3x',','))
    def test_real_source_pdf_counts(self):
        expected={'bsb-001':11,'bsb-002':15,'bsb-003':21,'bsb-004':25,'bsb-005':25}
        for key,n in expected.items():
            with self.subTest(key=key):
                data=extract(next((ROOT/key).glob('*.pdf')),key)
                self.assertEqual(len(data['rows']),n)
                self.assertTrue(all(row['evidence']['amount']['bbox'] for row in data['rows']))
    def test_section_boundary(self):
        d=extract(next((ROOT/'bsb-004').glob('*.pdf')))
        self.assertEqual(d['rows'][14]['account_group'],'hkd-current')
        self.assertEqual(d['rows'][15]['account_group'],'usd-savings')
    def test_no_fabricated_direction(self):
        d=extract(next((ROOT/'bsb-002').glob('*.pdf')))
        self.assertTrue(all(x['direction'] is None for x in d['rows']))
    def test_unknown_template(self):
        with self.assertRaises(ValueError):extract('unseen.pdf')
