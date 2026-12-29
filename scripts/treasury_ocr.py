"""Native-number recovery proxy on official U.S. Treasury financial reports.

This is real public financial document content, rendered from publisher PDFs;
degradation is controlled. Native text is a reference proxy, not independently
hand-verified transaction or financial cell labels. Only aggregates are stored.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time

import fitz
import numpy as np
from PIL import Image
from visual_benchmark import ROOT, transformed, restore, sha
from rapidocr_benchmark import load_model, verify_weights

PDFS = {
    "mts0102": {"source":"https://fiscal.treasury.gov/system/files/files/reports-statements/mts/mts0102.pdf",
                "sha256":"76762acaf94cc4cb9242b943ea84459b7e8b5f79ae593ea8d33afe40c7aa051d","pages":32},
    "mts0315": {"source":"https://fiscal.treasury.gov/system/files/files/reports-statements/mts/mts0315.pdf",
                "sha256":"8a5852fcba13469ddc4f0a93d00db14236c72cd374db75dbf47471e67c6a9aba","pages":36},
    "mts1024": {"source":"https://fiscal.treasury.gov/system/files/files/reports-statements/mts/mts1024.pdf",
                "sha256":"9e29aad0dfd6623715fe9e22ef5d54242ee29a2495f669b0e5929e69f372e1e1","pages":39}
}
CONDITIONS = ("clean","lowres_jpeg")
NUM = re.compile(r"(?<![\w.,])(?:\([-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)|[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\w.,])")


def numbers(text):
    """Exact numeric-string multiset, sign preserved, commas removed."""
    out = []
    for token in NUM.findall(text):
        token = token.replace(",", "").replace("−", "-")
        if token.startswith("("):
            token = "-"+token[1:-1].lstrip("-")
        out.append(token)
    return Counter(out)


def score(gold, pred):
    matched=sum((gold & pred).values())
    return {"reference_numeric_tokens": sum(gold.values()),"predicted_numeric_tokens":sum(pred.values()),
            "matched":matched}


def chosen_pages(n):
    """Ten evenly spaced zero-based pages beginning at page index 2."""
    return [round(2+i*(n-3)/9) for i in range(10)]


def cases(root):
    for ident, spec in PDFS.items():
        path=root/(ident+".pdf")
        if sha(path)!=spec["sha256"]:
            raise ValueError(f"Publisher file digest mismatch: {ident}")
        with fitz.open(path) as doc:
            if len(doc)!=spec["pages"]:
                raise ValueError("PDF page count differs from pinned manifest")
            for page_no in chosen_pages(len(doc)):
                pg=doc[page_no]
                # Exclude overlapping exact native word positions to avoid
                # counting duplicate hidden text at identical locations.
                unique={}
                for w in pg.get_text("words"):
                    key=(round(w[0],1),round(w[1],1),round(w[2],1),round(w[3],1),w[4])
                    unique.setdefault(key,w[4])
                gold=numbers(" ".join(unique.values()))
                pix=pg.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
                image=Image.frombytes("RGB",[pix.width,pix.height],pix.samples)
                yield ident,page_no,gold,image


def tesseract(image, restored):
    if restored:
        image=restore(image)
    f=io.BytesIO()
    image.save(f,format="PNG")
    p=subprocess.run(["tesseract","stdin","stdout","-l","eng","--psm","6"],
                     input=f.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                     timeout=120,check=True,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    return p.stdout.decode(errors="replace")


def evaluate(case):
    ident,page,gold,image=case
    model=load_model()
    out=[]
    for condition in CONDITIONS:
        im=transformed(image,condition)
        for method in ("tesseract_raw","tesseract_restored","rapidocr"):
            start=time.monotonic()
            error=False
            try:
                if method=="rapidocr":
                    result=model(np.asarray(im)[:,:,::-1].copy())
                    text="\n".join(result.txts) if result.txts is not None else ""
                else:
                    text=tesseract(im,method=="tesseract_restored")
                pred=numbers(text)
            except Exception:
                pred=Counter()
                error=True
            out.append({"document":ident,"page":page+1,"condition":condition,"method":method,
                        "error":error,"seconds":round(time.monotonic()-start,4),
                        **score(gold,pred)})
    return out


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[(row["condition"],row["method"])].append(row)
    result=[]
    for (condition,method),rr in sorted(groups.items()):
        n=len(rr);g=sum(r["reference_numeric_tokens"] for r in rr)
        p=sum(r["predicted_numeric_tokens"] for r in rr);m=sum(r["matched"] for r in rr)
        result.append({"condition":condition,"method":method,"pages":n,
                       "reference_numeric_tokens":g,"predicted_numeric_tokens":p,
                       "matched":m,"micro_recall":m/g if g else None,
                       "micro_precision":m/p if p else None,
                       "missing":g-m,"extra":p-m,
                       "errors":sum(r["error"] for r in rr),
                       "mean_seconds":sum(r["seconds"] for r in rr)/n})
    return result


def by_document(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r["document"],r["condition"],r["method"])].append(r)
    result=[]
    for (document,condition,method),rr in sorted(groups.items()):
        g=sum(r["reference_numeric_tokens"] for r in rr)
        p=sum(r["predicted_numeric_tokens"] for r in rr)
        m=sum(r["matched"] for r in rr)
        result.append({"document":document,"condition":condition,"method":method,
                       "pages":len(rr),"ref":g,"pred":p,"matched":m,
                       "recall":m/g if g else None,"precision":m/p if p else None})
    return result


def run(root, workers=2,stream=False):
    import cv2
    import onnxruntime
    import importlib.metadata
    cv2.setNumThreads(1)
    meta={"sources":PDFS,"selection":"Ten evenly spaced pages, indices 2 through last, per report",
          "conditions":CONDITIONS,"pymupdf":fitz.VersionBind,
          "tesseract":subprocess.check_output(["tesseract","--version"]).decode().splitlines()[0],
          "rapidocr":importlib.metadata.version("rapidocr"),"onnxruntime":onnxruntime.__version__,
          "weights":verify_weights(),"workers":workers}
    if stream:
        print(json.dumps({"meta":meta}),flush=True)
    records=[]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(evaluate,cases(root)):
            records.extend(rows)
            if stream:
                print(json.dumps({"records":rows}),flush=True)
    duration=round(time.monotonic()-start,2)
    if stream:
        print(json.dumps({"elapsed_seconds":duration}),flush=True)
    return {**meta,"elapsed_seconds":duration,
            "scope":"Real published U.S. Treasury monthly reports; numeric text multiset proxy, not field or transaction extraction or scanned-original accuracy.",
            "summary":aggregate(records),"records":records,"per_document":by_document(records)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=run(a.root,a.workers,True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
