"""Read-only local benchmark explorer. Serves only published synthetic example documents."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import argparse,json,re
import fitz

ROOT=Path(__file__).resolve().parent
RESULTS={'statement':'statement_benchmark.json','ocr':'ocr_probe.json','restoration':'ocr_restore.json','receipts':'cord_receipts.json','payslips':'payslip_ner.json','selective':'payslip_selective.json','sources':'source_audit.json','finqa':'finqa_retrieval.json','visual-ocr':'visual_bank_ocr.json','visual-neural':'visual_bank_rapidocr.json','treasury':'treasury_ocr.json','vlm-oracle':'paddlevl_oracle_crop.json','vlm-pilot':'paddlevl_bank_pilot.json','vlm-treasury-crop':'treasury_vlm_crop.json','vlm-internvl':'internvl_treasury.json'}
class Handler(BaseHTTPRequestHandler):
    def respond(self,data,ctype,status=200):
        self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(data)));self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        route=urlparse(self.path).path
        if route in ('/','/style.css','/app.js'):
            filename={'/':'index.html','/style.css':'style.css','/app.js':'app.js'}[route];ctype={'/':'text/html; charset=utf-8','/style.css':'text/css','/app.js':'application/javascript'}[route];return self.respond((ROOT/'web'/filename).read_bytes(),ctype)
        if route.startswith('/api/results/'):
            name=route.split('/')[-1]
            if name in RESULTS:
                path=ROOT/'results'/RESULTS[name]
                if path.is_file():return self.respond(path.read_bytes(),'application/json')
        m=re.fullmatch(r'/api/page/(bsb-00[1-5])/(\d{1,2})',route)
        if m:
            ident,num=m.group(1),int(m.group(2));path=ROOT/'datasets'/'bankstatemently'/ident/f'{ident}-statement.pdf'
            with fitz.open(path) as doc:
                if not 1<=num<=len(doc):return self.respond(b'page not found','text/plain',404)
                p=doc[num-1];pix=p.get_pixmap(dpi=144,alpha=False);return self.respond(pix.tobytes('png'),'image/png')
        return self.respond(b'not found','text/plain',404)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8080);p.add_argument('--host',default='127.0.0.1');a=p.parse_args();print(f'LedgerLens benchmark: http://{a.host}:{a.port}',flush=True);ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
