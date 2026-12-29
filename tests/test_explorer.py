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
