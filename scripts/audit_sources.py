"""Record source provenance and structural counts; these are not model scores."""
import argparse, hashlib, json, subprocess
from pathlib import Path
import fitz

def audit(root):
    out = {'bankstatemently': [], 'finqa': {}, 'payslips': {}, 'revisions': {}}
    for name in ('bankstatemently', 'finqa', 'payslips'):
        out['revisions'][name] = subprocess.check_output(['git','-C',str(root/name),'rev-parse','HEAD'], text=True).strip()
    for pdf in sorted((root/'bankstatemently'/'datasets').rglob('*.pdf')):
        meta = json.loads((pdf.parent/'statement-info.json').read_text())
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        with fitz.open(pdf) as doc:
            assert digest == meta['contentHash'], pdf.name
            assert len(doc) == meta['pages'], pdf.name
            out['bankstatemently'].append({'id':meta['id'], 'sha256':digest, 'pages':len(doc),'declared_rows':meta['transactionCount'],'country':meta['country'],'language':meta['language'], 'text_chars':sum(len(p.get_text()) for p in doc)})
    for split in ('train','dev','test'):
        out['finqa'][split] = len(json.loads((root/'finqa'/'dataset'/f'{split}.json').read_text()))
    for split in ('train','test'):
        out['payslips'][split] = sum(p.is_file() for p in (root/'payslips'/split/'annotations').rglob('*'))
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('data/raw')); ap.add_argument('--output',type=Path,default=Path('results/source_audit.json')); a=ap.parse_args()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(audit(a.root),indent=2)+'\n')
    print(a.output)

if __name__=='__main__': main()
