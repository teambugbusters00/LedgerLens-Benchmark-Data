import json,unittest,threading,urllib.request,urllib.error
from server import Handler,ThreadingHTTPServer

class ExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler);cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start();cls.base=f'http://127.0.0.1:{cls.server.server_port}'
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def get(self,path):
        with urllib.request.urlopen(self.base+path) as r:return r.read()
    def test_home(self):self.assertIn(b'Transaction evidence explorer',self.get('/'))
    def test_result_data(self):
        d=json.loads(self.get('/api/results/statement'));self.assertEqual(d['summary']['coordinate_matches'],255);self.assertEqual(d['summary']['parsed_candidates'],97)
    def test_page_image(self):self.assertTrue(self.get('/api/page/bsb-001/2').startswith(b'\x89PNG'))
    def test_unknown(self):
        with self.assertRaises(urllib.error.HTTPError) as e:self.get('/api/page/bsb-001/99')
        self.assertEqual(e.exception.code,404)

    def test_v2_results_are_measured(self):
        d=json.loads(self.get('/api/results/finqa'))
        self.assertEqual(d['test']['learned']['questions'],1147)
        self.assertGreater(d['test']['learned']['gold_recall_at_5'],d['test']['bm25']['gold_recall_at_5'])
        t=json.loads(self.get('/api/results/treasury'))
        self.assertEqual(len(t['records']),180)
        self.assertEqual(sum(r['error'] for r in t['records']),0)
        v=json.loads(self.get('/api/results/vlm-pilot'))
        self.assertLessEqual(v['completed_image_conditions'],v['planned_image_conditions'])
        self.assertIn(v['status'],['partial_running','completed','completed_with_errors'])

    def test_v2_home(self):
        self.assertIn(b'EXPANDED RESEARCH',self.get('/'))
