import unittest
from ledgerlens.intake_gate import document_gate, memo_gate


class GateTests(unittest.TestCase):
    def test_verified(self):
        self.assertEqual(document_gate([{'id':'1','status':'verified'}], ['1']).state,'ready_for_evidence_review')
    def test_pending(self):
        self.assertEqual(document_gate([{'id':'1','status':'processing'}], ['1']).state,'pending')
    def test_missing(self):
        self.assertEqual(document_gate([], ['1']).state,'review')
    def test_low_confidence(self):
        self.assertEqual(document_gate([{'id':'1','status':'low_confidence'}], ['1']).state,'review')
    def test_failed_capture(self):
        self.assertEqual(document_gate([{'id':'1','status':'failed'}], ['1'],mode='capture').state,'review')
    def test_capture_missing_result(self):
        self.assertEqual(document_gate([{'id':'1','status':'completed'}], ['1'],mode='capture').state,'review')
    def test_capture_result(self):
        self.assertEqual(document_gate([{'id':'1','status':'completed','result':{'transactions':[]}}], ['1'],mode='capture').state,'ready_for_evidence_review')
    def test_hold(self):
        self.assertEqual(document_gate([{'id':'1','status':'verified','hold':{'reason':'review'}}], ['1']).state,'review')
    def test_required(self):
        self.assertEqual(document_gate([{'id':'1','status':'required'}], ['1']).state,'review')
    def test_unknown(self):
        self.assertEqual(document_gate([{'id':'1','status':'something_new'}], ['1']).state,'review')
    def test_stale_memo(self):
        self.assertEqual(memo_gate({'synthesis_in_progress':False,'last_run_status':'completed','is_stale':True}).state,'review')
    def test_failed_memo(self):
        self.assertEqual(memo_gate({'synthesis_in_progress':False,'last_run_status':'failed','is_stale':False}).state,'review')
    def test_fresh_memo(self):
        self.assertEqual(memo_gate({'synthesis_in_progress':False,'last_run_status':'completed','is_stale':False}).state,'ready_for_evidence_review')
    def test_duplicate(self):
        self.assertEqual(document_gate([{'id':'1','status':'verified'},{'id':'1','status':'verified'}], ['1']).state,'review')
    def test_no_expected(self):
        self.assertEqual(document_gate([], []).state,'review')
    def test_missing_expected_id(self):
        self.assertEqual(document_gate([{'id':'1','status':'verified'}], ['1','2']).state,'review')
