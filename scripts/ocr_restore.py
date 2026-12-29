"""Fixed preprocessing experiment; compares matched numeric-token multiset against native PDF proxy."""
import argparse, collections, concurrent.futures, io, json, os, subprocess, time
from pathlib import Path
import fitz
from PIL import Image, ImageFilter, ImageOps
from ocr_probe import tokens


def run(job):
    path,idx,condition=job
    with fitz.open(path) as doc:
        page=doc[idx]; ref=tokens(page.get_text()); pix=page.get_pixmap(dpi=180,alpha=False)
    img=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    if condition=='blurred': img=img.filter(ImageFilter.GaussianBlur(1.8))
    elif condition=='low_res_jpeg': img=img.resize((max(1,img.width//2),max(1,img.height//2)))
    b=io.BytesIO();img.save(b,format='JPEG',quality=30 if condition=='low_res_jpeg' else 95);b.seek(0)
    degraded=Image.open(b).convert('L')
    if condition=='low_res_jpeg':
        degraded=degraded.resize((degraded.width*2,degraded.height*2),Image.Resampling.LANCZOS)
    restored=ImageOps.autocontrast(degraded).filter(ImageFilter.UnsharpMask(radius=2,percent=180,threshold=4))
    b=io.BytesIO();restored.save(b,format='PNG')
    start=time.monotonic();p=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','6'],input=b.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'1'},timeout=120)
    pred=tokens(p.stdout.decode(errors='replace'))
    return {'document':path.stem,'page':idx+1,'condition':condition,'native_token_count':sum(ref.values()),'ocr_token_count':sum(pred.values()),'matches':sum((ref&pred).values()),'seconds':round(time.monotonic()-start,3)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('data/raw/bankstatemently'));ap.add_argument('--output',type=Path,default=Path('results/ocr_restore.json'));a=ap.parse_args()
    jobs=[]
    for path in sorted((a.root/'datasets').rglob('*.pdf')):
        with fitz.open(path) as doc: n=len(doc)
        jobs.extend((path,i,c) for i in range(n) for c in ('clean','blurred','low_res_jpeg'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex: rows=list(ex.map(run,jobs))
    summary={}
    for c in ('clean','blurred','low_res_jpeg'):
        rr=[r for r in rows if r['condition']==c]; ref=sum(r['native_token_count'] for r in rr);pred=sum(r['ocr_token_count'] for r in rr);m=sum(r['matches'] for r in rr)
        summary[c]={'pages':len(rr),'native_tokens':ref,'recognized_tokens':pred,'matched':m,'recall':m/ref if ref else None,'precision':m/pred if pred else None,'mean_seconds':sum(r['seconds'] for r in rr)/len(rr)}
    a.output.write_text(json.dumps({'note':'Preliminary paired proxy comparison on previously seen five synthetic PDFs, not a held-out evaluation. Fixed non-generative restoration; no transaction-level accuracy claim. Regex may include other numeric strings.','summary':summary,'pages':rows},indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
