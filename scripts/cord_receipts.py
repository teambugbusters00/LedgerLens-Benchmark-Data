"""External real receipt test: total-price grounding proxy, no model training on test split."""
import argparse, concurrent.futures, io, json, os, re, subprocess, time
from pathlib import Path
from decimal import Decimal, InvalidOperation
import pyarrow.parquet as pq
from PIL import Image, ImageOps, ImageFilter


def number(text):
    if not isinstance(text,str): return None
    text=re.sub(r'[^0-9.,]','',text)
    if not text: return None
    if re.search(r'[.,]\d{2}$',text): text=text[:-3].replace('.','').replace(',','')+'.'+text[-2:]
    else: text=text.replace('.','').replace(',','')
    try: return Decimal(text)
    except InvalidOperation: return None


def candidates(text):
    return [(m.group(),number(m.group())) for m in re.finditer(r'(?<!\d)\d[\d.,]*(?!\d)',text)]


def one(job):
    index,row=job;gt=json.loads(row['ground_truth'])['gt_parse']; total=number(gt.get('total',{}).get('total_price'))
    if total is None: return {'id':index,'labeled':False}
    image=Image.open(io.BytesIO(row['image']['bytes'])).convert('L'); image.thumbnail((1050,1800),Image.Resampling.LANCZOS)
    metrics={}
    for name,img in [('raw',image),('restored',ImageOps.autocontrast(image).filter(ImageFilter.UnsharpMask(radius=2,percent=180,threshold=4)))]:
        b=io.BytesIO();img.save(b,format='PNG');start=time.monotonic();p=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','6'],input=b.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=90,env={**os.environ,'OMP_THREAD_LIMIT':'1'})
        text=p.stdout.decode(errors='replace'); all_values={v for _,v in candidates(text)}
        # Strictly use an explicit total-like label; abstain on conflicting candidates.
        labeled=[]
        for line in text.splitlines():
            if re.search(r'\b(?:sub\s*total|subtotal|tax|change|kembali|discount|diskon)\b',line,re.I):continue
            if re.search(r'\b(?:grand\s*total|total\s*bayar|total|jumlah)\b',line,re.I):
                values=[v for _,v in candidates(line) if v is not None]
                if values:labeled.append(values[-1])
        unique=set(labeled); pred=next(iter(unique)) if len(unique)==1 else None
        metrics[name]={'total_seen':total in all_values,'emitted':pred is not None,'correct':pred==total,'elapsed_s':round(time.monotonic()-start,3)}
    return {'id':index,'labeled':True,**metrics}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parquet',type=Path,default=Path('data/raw/cord/test.parquet'));ap.add_argument('--output',type=Path,default=Path('results/cord_receipts.json'));a=ap.parse_args()
    rows=pq.ParquetFile(a.parquet);out=[];index=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for batch in rows.iter_batches(batch_size=8):
            data=batch.to_pylist();out.extend(ex.map(one,enumerate(data,start=index)));index+=len(data)
    summary={};labeled=[x for x in out if x['labeled']]
    for condition in ('raw','restored'):
        rr=[x[condition] for x in labeled]; emitted=sum(x['emitted'] for x in rr);correct=sum(x['correct'] for x in rr)
        summary[condition]={'labeled':len(rr),'total_seen':sum(x['total_seen'] for x in rr),'emitted':emitted,'correct':correct,'wrong':emitted-correct,'abstained':len(rr)-emitted,'accuracy_all':correct/len(rr),'precision_emitted':correct/emitted if emitted else None}
    a.output.write_text(json.dumps({'note':'CORD v2 official test, fixed OCR preprocessing from bank probe. Ground-truth total amount only; token presence is not extraction accuracy. Locale-normalization heuristics and total-label rules are limited, English OCR on Indonesian receipts. No receipt text or images published.','summary':summary,'examples':out},indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
