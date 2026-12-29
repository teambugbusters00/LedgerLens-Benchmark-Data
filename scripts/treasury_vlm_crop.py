"""Real financial-document oracle token-recognition diagnostic.

Each selected native PDF word box is supplied as a crop. This is not financial
field detection, table structure recovery, or whole-page extraction. Reports
are original U.S. Treasury public financial statements (pinned digests).
"""
import argparse
from collections import defaultdict
import io
import json
import math
import os
from pathlib import Path
import re
import random
import subprocess
import time

import fitz
from PIL import Image,ImageOps
from visual_benchmark import transformed,sha
from treasury_ocr import PDFS,chosen_pages,numbers
from paddle_vlm_benchmark import LocalPaddleVL,WEIGHT_SHA,check_local_model

CONDITIONS=("clean","lowres_jpeg")
MONEYLIKE=re.compile(r"(?:\$)?(?:\([-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)|[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?)")


def selected_words(page):
    """Two evenly spaced money-like native numbers, selected before inference."""
    unique={}
    for w in page.get_text("words"):
        st=w[4].strip()
        if not MONEYLIKE.fullmatch(st):
            continue
        ref=numbers(st)
        if sum(ref.values())!=1:
            continue
        key=(round(w[0],1),round(w[1],1),round(w[2],1),round(w[3],1),st)
        unique.setdefault(key,(fitz.Rect(w[:4]),next(iter(ref))))
    vals=sorted(unique.values(),key=lambda v:(v[0].y0,v[0].x0,v[0].y1,v[0].x1))
    ix=sorted({min(len(vals)-1,len(vals)//3),min(len(vals)-1,2*len(vals)//3)}) if vals else []
    return [vals[i] for i in ix]


def selected_cases(root):
    for ident,spec in PDFS.items():
        path=root/(ident+".pdf")
        if sha(path)!=spec["sha256"]:
            raise ValueError(f"Source mismatch {ident}")
        with fitz.open(path) as doc:
            if len(doc)!=spec["pages"]:
                raise ValueError("Source page count mismatch")
            for no in chosen_pages(len(doc)):
                page=doc[no]
                if page.rotation!=0:
                    raise ValueError("Rotated page requires explicit coordinate transform")
                pix=page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
                image=Image.frombytes("RGB",[pix.width,pix.height],pix.samples)
                for slot,(box,gold) in enumerate(selected_words(page)):
                    b=(max(0,(box.x0-page.rect.x0)*2-4),
                       max(0,(box.y0-page.rect.y0)*2-3),
                       min(image.width,(box.x1-page.rect.x0)*2+4),
                       min(image.height,(box.y1-page.rect.y0)*2+3))
                    yield {"id":f"{ident}-{no+1:02d}-{slot}",
                           "doc":ident,"page":no+1,"gold":gold,"box":b,"image":image}


def crop(case,condition):
    base=case["image"];image=transformed(base,condition)
    b=case["box"]
    scaled=tuple(round(v*(image.width/base.width if j%2==0 else image.height/base.height))
                 for j,v in enumerate(b))
    im=image.crop(scaled)
    ratio=min(4,max(1,math.ceil(48/max(1,im.height)),math.ceil(64/max(1,im.width))))
    if ratio>1:
        im=im.resize((im.width*ratio,im.height*ratio),Image.Resampling.LANCZOS)
    return ImageOps.expand(im,border=8,fill="white")


def unique_number(text):
    n=numbers(text)
    return next(iter(n)) if sum(n.values())==1 else None


def tesseract(image):
    f=io.BytesIO();image.save(f,format="PNG")
    r=subprocess.run(["tesseract","stdin","stdout","-l","eng","--psm","7"],
                     input=f.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                     timeout=60,check=True,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    return r.stdout.decode(errors="replace")


def paired_bootstrap(records,trials=2000,seed=47):
    rng=random.Random(seed)
    out=[]
    for condition in CONDITIONS:
        pairs={}
        for r in records:
            if r["condition"]==condition:
                pairs.setdefault(r["id"],{})[r["method"]]=r
        groups=defaultdict(list)
        for pair in pairs.values():
            if set(pair)!={"tesseract_crop","paddlevl_crop"}:
                continue
            a,b=pair["tesseract_crop"],pair["paddlevl_crop"]
            groups[(a["doc"],a["page"])].append(int(b["correct"])-int(a["correct"]))
        if not groups:
            continue
        pools=list(groups.values());values=[]
        for _ in range(trials):
            sampled=[pools[rng.randrange(len(pools))] for _ in pools]
            values.append(sum(sum(x) for x in sampled)/sum(len(x) for x in sampled))
        values.sort()
        out.append({"condition":condition,"clusters":len(pools),
                    "paired_examples":sum(map(len,pools)),
                    "difference":sum(map(sum,pools))/sum(map(len,pools)),
                    "ci95":[values[int(.025*(trials-1))],values[int(.975*(trials-1))]],
                    "resamples":trials,"unit":"source PDF page"})
    return out


def run(root,checkpoint,stream=False,output=None,resume=False):
    weights=check_local_model(checkpoint)
    start=time.monotonic()
    model=LocalPaddleVL(checkpoint,"bfloat16",3)
    info={"model":"PaddleOCR-VL-1.8-0.9B","weights_sha256":WEIGHT_SHA,
          "checkpoint_sha256":weights,"torch":model.torch.__version__,
          "transformers":model.transformers.__version__,"load_seconds":round(time.monotonic()-start,3),
          "sources":PDFS,"selection":"Up to two evenly spaced comma-grouped native numeric words per each of the pre-selected 30 pages; exact word crop plus margins; no full-page localization.",
          "conditions":CONDITIONS,"max_new_tokens":24,
          "tesseract":subprocess.check_output(["tesseract","--version"]).decode().splitlines()[0],
          "scope":"Real government financial document native numeric-word oracle crop recognition; values not independently manually verified and not necessarily monetary fields."}
    if stream:
        print(json.dumps({"meta":info}),flush=True)
    records=[];cases=list(selected_cases(root));planned=len(cases)*len(CONDITIONS)*2
    expected={(c['id'],cond,method) for c in cases for cond in CONDITIONS for method in ('tesseract_crop','paddlevl_crop')}
    if resume and output is not None and output.exists():
        previous=json.loads(output.read_text())
        for k in ('model','weights_sha256','checkpoint_sha256','torch','transformers','sources','selection','conditions','max_new_tokens','scope'):
            if json.dumps(previous.get(k),sort_keys=True)!=json.dumps(info.get(k),sort_keys=True):
                raise ValueError('Resume configuration mismatch')
        records=previous['records']
    seen={(r['id'],r['condition'],r['method']) for r in records}
    if len(seen)!=len(records) or seen-expected:raise ValueError('Invalid prior outcome records')
    start=time.monotonic()
    def finish(status):
        groups=defaultdict(list)
        for row in records:
            groups[(row["condition"],row["method"])].append(row)
        summary=[]
        for (condition,method),rr in sorted(groups.items()):
            n=len(rr);c=sum(r["correct"] for r in rr);e=sum(r["emitted"] for r in rr)
            summary.append({"condition":condition,"method":method,"n":n,"correct":c,
                            "wrong":e-c,"abstained":n-e,"errors":sum(r["error"] for r in rr),
                            "accuracy":c/n,"precision":c/e if e else None,
                            "mean_seconds":sum(r["seconds"] for r in rr)/n})
        result={**info,"status":status,"selected_numeric_crops":len(cases),
                "selected_pages_with_crops":len({(c["doc"],c["page"]) for c in cases}),
                "planned_records":planned,"completed_records":len(records),
                "elapsed_seconds":round(time.monotonic()-start,2),
                "summary":summary,"records":records,
                "paired_page_bootstrap":paired_bootstrap(records) if status.startswith("completed") else []}
        if output is not None:
            output.parent.mkdir(parents=True,exist_ok=True)
            temp=output.with_suffix(output.suffix+".partial")
            temp.write_text(json.dumps(result,indent=2)+"\n")
            temp.replace(output)
        return result
    if stream:
        print(json.dumps({"selection":{"selected_numeric_crops":len(cases),
                                      "planned_records":planned,
                                      "pages":len({(c["doc"],c["page"]) for c in cases})}}),flush=True)
    for case in cases:
        for condition in CONDITIONS:
            im=crop(case,condition)
            for method in ("tesseract_crop","paddlevl_crop"):
                key=(case["id"],condition,method)
                if key in seen:continue
                t=time.monotonic();n=0;cap=False
                try:
                    if method=="paddlevl_crop":
                        text,n,cap=model.recognize(im,24)
                    else:
                        text=tesseract(im)
                    pred=unique_number(text);error=False
                except Exception as e:
                    if stream:
                        print(json.dumps({"error_kind":type(e).__name__}),flush=True)
                    pred=None;error=True
                row={"id":case["id"],"doc":case["doc"],"page":case["page"],"condition":condition,
                     "method":method,"correct":pred is not None and pred==case["gold"],
                     "emitted":pred is not None,"error":error,"seconds":round(time.monotonic()-t,4),
                     "generated_tokens":n,"generation_cap_reached":cap}
                records.append(row);seen.add(key)
                if stream:
                    print(json.dumps({"records":[row]}),flush=True)
            finish("partial_running")
    if seen!=expected:return finish("incomplete")
    return finish("completed_with_errors" if any(r["error"] for r in records) else "completed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.output.exists() and not a.resume:
        p.error("Output already exists")
    run(a.root,a.checkpoint,True,a.output,a.resume)


if __name__=="__main__":
    main()
