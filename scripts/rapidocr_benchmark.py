"""Independent neural OCR baseline using publisher-bundled RapidOCR models.

Uses the same image tasks and transformations as visual_benchmark.py. No
remote inference. Raw documents, recognized text and predicted values remain
local. The OCR model was not fine-tuned on the benchmark.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import re
import threading
import time

import numpy as np
from visual_benchmark import (ROOT, CONDITIONS, SEED, PIL_VERSION, amount, bank_cases,
                              cord_cases, extract_ocr, record, sha, summarize, transformed)

EXPECTED = {
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    "PP-OCRv6_rec_small.onnx": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    "PP-OCRv6_det_small.onnx": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"
}
LOCAL = threading.local()
LABELS = {
    "bank": re.compile(r"\b(?:ending\s+balance|closing\s+balance|balance\s+carried\s+forward|balance\s+at\s+statement\s+end)\b", re.I),
    "cord": re.compile(r"\b(?:grand\s*total|total\s*bayar|total|jumlah)\b", re.I)
}


def verify_weights():
    import rapidocr
    base = Path(rapidocr.__file__).parent/"models"
    observed = {n: sha(base/n) for n in EXPECTED}
    if observed != EXPECTED:
        raise RuntimeError("Bundled checkpoint digest mismatch")
    return {n: {"sha256": h, "bytes": (base/n).stat().st_size} for n,h in observed.items()}


def load_model():
    if not hasattr(LOCAL, "engine"):
        from rapidocr import RapidOCR
        LOCAL.engine = RapidOCR(params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Global.log_level": "warning"
        })
    return LOCAL.engine


def rectangles(boxes, texts):
    out = []
    for box, text in zip(boxes, texts):
        b = np.asarray(box)
        out.append((float(b[:,0].min()), float(b[:,1].min()),
                    float(b[:,0].max()), float(b[:,1].max()), str(text)))
    return out


def height(b):
    return max(b[3]-b[1], 1.)


def aligned_below(a, b, limit):
    h = max(height(a), height(b))
    gap = b[1]-a[3]
    overlap = min(a[2], b[2])-max(a[0], b[0])
    return (-h*.2 <= gap <= h*limit and
            (overlap > 0 or abs(a[0]-b[0]) <= h*1.5))


def box_extract(rows, dataset):
    """Value bindings use explicit label, same-row or nearby aligned boxes only."""
    found = set()
    pat = LABELS[dataset]
    for a in rows:
        label = a[4]
        if dataset == "cord" and re.search(r"\b(?:subtotal|sub\s*total|tax|change|discount)\b", label, re.I):
            continue
        anchors = [(a, label)]
        if not pat.search(label):
            anchors += [(b, label+" "+b[4]) for b in rows if b != a and aligned_below(a,b,1.5)]
        for anchor, joined in anchors:
            m = pat.search(joined)
            if not m:
                continue
            tail = joined[m.end():].strip(" :")
            inline = amount(tail, dataset)
            if inline is not None:
                found.add(inline)
                continue
            # Candidate must be an amount-only OCR box. Require a unique
            # geometric value, not simply a numerically plausible amount.
            nearby = set()
            for b in rows:
                value = amount(b[4], dataset)
                if value is None or b == anchor:
                    continue
                h = max(height(anchor), height(b))
                same_line = abs((anchor[1]+anchor[3]-b[1]-b[3])/2) <= .65*h
                on_right = b[0] >= anchor[2]-.2*h and b[0]-anchor[2] <= 15*h
                if (same_line and on_right) or aligned_below(anchor,b,3):
                    nearby.add(value)
            if len(nearby) == 1:
                found.update(nearby)
    return next(iter(found)) if len(found)==1 else None


def evaluate_case(case):
    engine = load_model()
    rows = []
    for condition in CONDITIONS:
        im = transformed(case["image"], condition)
        start = time.monotonic()
        error = False
        try:
            # RapidOCR's ndarray interface expects BGR.
            output = engine(np.asarray(im)[:,:,::-1].copy())
            texts = list(output.txts) if output.txts is not None else []
            boxes = rectangles(output.boxes, texts) if output.boxes is not None else []
            pred_line = extract_ocr("\n".join(texts), case["dataset"])
            pred_box = box_extract(boxes, case["dataset"])
        except Exception:
            pred_line = pred_box = None
            error = True
        elapsed = time.monotonic()-start
        for method, pred in (("rapidocr_line", pred_line), ("rapidocr_box", pred_box),
                             ("rapidocr_agreement", pred_line if pred_line==pred_box else None)):
            row = record(case, condition, method, pred, error, elapsed)
            row.pop("_prediction")
            rows.append(row)
    return rows


def run(dataset, font_dir, cord, workers=2, stream=False):
    import cv2
    import onnxruntime
    cv2.setNumThreads(1)
    weights = verify_weights()
    meta = {
        "dataset": dataset, "seed": SEED, "conditions": CONDITIONS,
        "Pillow": PIL_VERSION, "rapidocr": importlib.metadata.version("rapidocr"),
        "onnxruntime": onnxruntime.__version__, "opencv": cv2.__version__,
        "numpy": np.__version__, "weights": weights,
        "font_sha256": {n:sha(font_dir/n) for n in ("DejaVuSans.ttf","DejaVuSans-Bold.ttf")}
                       if dataset=="bank" else None,
        "workers": workers, "onnxruntime_intra_threads": 2
    }
    if stream:
        print(json.dumps({"meta": meta}),flush=True)
    t = time.monotonic()
    cases = bank_cases(font_dir) if dataset == "bank" else cord_cases(cord)
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(evaluate_case, cases):
            records.extend(rows)
            if stream:
                print(json.dumps({"records": rows}),flush=True)
    seconds = round(time.monotonic()-t,2)
    if stream:
        print(json.dumps({"elapsed_seconds": seconds}),flush=True)
    return {**meta,"elapsed_seconds": seconds,
            "note":"Synthetic controlled statement images, not real bank accuracy; no model training on examples. Geometry designed after observing Tesseract layout failures, so this is exploratory, not blinded held-out."
                   if dataset=="bank" else "Official real CORD test, total amount only.",
            "summary":summarize(records), "records":records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=("bank","cord"),required=True)
    p.add_argument("--font-dir",type=Path,default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--cord",type=Path,default=ROOT/"data/raw/cord/test.parquet")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=run(a.dataset,a.font_dir,a.cord,a.workers,stream=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
