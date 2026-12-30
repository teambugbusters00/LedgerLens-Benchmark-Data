import unittest
from dts_full_table import extract_rows, score, agreement
def w(x,y,t,wid=10):
    return (x,y,x+wid,y+8,t)
HEAD=[w(95,90,"Deposits",26),w(192,90,"Today",23),w(362,90,"Withdrawals",40),w(463,90,"Today",23)]
class DTS(unittest.TestCase):
    def test_middle_missing_does_not_shift_spatial(self):
        words=HEAD+[w(45,120,"Tax",18),w(210,120,"7",8),w(287,120,"999",19)]
        spatial=extract_rows(words,1,"spatial")[0];last=extract_rows(words,1,"last3")[0]
        self.assertEqual(spatial["values"],[7,None,999]);self.assertEqual(last["values"],[None,7,999])
        self.assertIsNone(spatial["value_bbox"][1])
    def test_side_and_label_not_amount(self):
        g=[{"side":"Deposits","label":"Tax","values":[1,2,3]},{"side":"Withdrawals","label":"Tax","values":[8,9,10]}]
        p=[{"side":"Deposits","label":"Tax","values":[8,9,10]}]
        r=score(g,p);self.assertEqual(r["correct_fields"],0);self.assertEqual(r["wrong_emitted_fields"],3)
        self.assertEqual(r["label_matches"],1);self.assertFalse(r["document_exact"])
    def test_consensus_abstains_on_disagreement(self):
        a={"side":"Deposits","label":"Tax","page":1,"label_bbox":[45,120,65,128],"values":[1,2,3],"value_bbox":[[210,120,218,128]]*3}
        b={**a,"values":[1,8,None]}
        self.assertEqual(agreement([a],[b])[0]["values"],[1,None,None])
    def test_missing_header_abstains(self):
        self.assertEqual(extract_rows([w(45,120,"Tax",18),w(210,120,"7",8)],1,"spatial"),[])
if __name__=="__main__":unittest.main()
