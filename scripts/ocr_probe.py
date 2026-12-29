"""Measure monetary-token retention against native PDF text, not transaction ground truth."""
import argparse, collections, concurrent.futures, io, json, os, re, subprocess, time
from pathlib import Path
import fitz
from PIL import Image, ImageFilter

PATTERN = re.compile(r'(?<![\d.,])(?:[-−]\s*)?(?:\d{1,3}(?:[ ,.]\d{3})+|\d+)[.,]\d{2}(?![\d.,])')

def tokens(text):
    text = text.replace('\u00a0',' ').replace('\u202f',' ')
    out = []
    for value in PATTERN.findall(text):
        value = value.replace('−','-').replace(' ','')
        out.append(value[:-3].replace(',','').replace('.','')+'.'+value[-2:])
    return collections.Counter(out)


def one(job):
    path, page_index, condition = job
    with fitz.open(path) as doc:
        page = doc[page_index]
        reference = tokens(page.get_text())
        pix = page.get_pixmap(dpi=180, alpha=False)
    image = Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    if condition == 'blurred':
        image = image.filter(ImageFilter.GaussianBlur(1.8))
    elif condition == 'low_res_jpeg':
        image = image.resize((max(1,image.width//2),max(1,image.height//2)))
    buf = io.BytesIO(); image.save(buf, format='JPEG', quality=30 if condition=='low_res_jpeg' else 95)
    start=time.monotonic()
    proc=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','6'],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'1'},timeout=120)
    pred=tokens(proc.stdout.decode(errors='replace'))
    return {'document':path.stem,'page':page_index+1,'condition':condition,'native_token_count':sum(reference.values()),'ocr_token_count':sum(pred.values()),'matches':sum((reference&pred).values()),'seconds':round(time.monotonic()-start,3)}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('data/raw/bankstatemently')); ap.add_argument('--output',type=Path,default=Path('results/ocr_probe.json')); args=ap.parse_args()
    jobs=[]
    for path in sorted((args.root/'datasets').rglob('*.pdf')):
        with fitz.open(path) as doc: n=len(doc)
        jobs.extend((path,i,c) for i in range(n) for c in ('clean','blurred','low_res_jpeg'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex: rows=list(ex.map(one,jobs))
    summary={}
    for condition in ('clean','blurred','low_res_jpeg'):
        group=[r for r in rows if r['condition']==condition]; ref=sum(r['native_token_count'] for r in group); pred=sum(r['ocr_token_count'] for r in group); matched=sum(r['matches'] for r in group)
        summary[condition]={'pages':len(group),'native_tokens':ref,'recognized_tokens':pred,'matched':matched,'recall':matched/ref if ref else None,'precision':matched/pred if pred else None,'mean_seconds':sum(r['seconds'] for r in group)/len(group)}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps({'note':'Native PDF token multiset is a proxy only; no row alignment or external ground truth. English-only OCR; mixed-language coverage limited. Regex includes some nonmonetary numeric strings. No model pipeline or loan decision accuracy inferred.','tesseract':subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0],'summary':summary,'pages':rows},indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
