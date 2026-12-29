import unittest
from ledgerlens.verify import verify_statement, money


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{'amount':'15.25','direction':'credit','balance':'115.25','evidence_id':'p1:r1'}, {'amount':'20.00','direction':'debit','balance':'95.25','evidence_id':'p1:r2'}]
    def test_consistent(self):
        self.assertEqual(verify_statement('100.00', self.rows, '95.25')['status'], 'consistent')
    def test_wrong_direction(self):
        self.rows[0]['direction']='debit'; self.assertEqual(verify_statement('100.00',self.rows,'95.25')['status'],'review')
    def test_missing_row(self):
        self.assertEqual(verify_statement('100.00',self.rows[1:],'95.25')['status'],'review')
    def test_duplicate_evidence(self):
        self.rows[1]['evidence_id']='p1:r1'; self.assertEqual(verify_statement('100.00',self.rows,'95.25')['status'],'review')
    def test_missing_value(self):
        self.rows[0]['amount']=None; self.assertEqual(verify_statement('100.00',self.rows,'95.25')['status'],'review')
    def test_nan(self):
        with self.assertRaises(ValueError): money('NaN')
    def test_float(self):
        with self.assertRaises(ValueError): money(0.1)
    def test_closing_balance(self):
        self.assertEqual(verify_statement('100.00',self.rows,'99.25')['status'],'review')

if __name__=='__main__': unittest.main()
