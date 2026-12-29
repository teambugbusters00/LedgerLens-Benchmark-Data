"""Paired document-image benchmark for CORD and independently generated layouts.

Only a local CORD archive with the pinned digest is accepted. No external API
or model downloads occur in this program. The synthetic bank fixtures are a
controlled challenge, never represented as customer statements.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps, __version__ as PIL_VERSION

ROOT = Path(__file__).resolve().parents[1]
CORD_SHA = "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7"
SEED = 20261230
CONDITIONS = ("clean", "blur", "lowres_jpeg")
LAYOUTS = ("right_header", "footer_box", "side_summary", "split_columns")
BANK_LABELS = ("ending balance", "closing balance", "balance carried forward",
               "balance at statement end")
MONEY = r"(?<![\w.,])(?:Rp\s*|\$\s*)?\d+(?:[.,]\d+)*(?![\w.,])"
MODEL_PROMPTS = {
    "cord": "Read the final total amount actually printed on this receipt, not subtotal, tax, or amount paid. Return only one exact numeric amount or UNKNOWN if unclear. Do not calculate.",
    "bank": "Read the final closing or ending balance actually printed on this bank statement. Ignore opening balance, account ID, and transaction amounts. Return one exact numeric amount or UNKNOWN if unclear. Do not calculate.",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def amount(text, dataset):
    """Strict stated locale conventions; never silently discard extra text."""
    if not isinstance(text, str):
        return None
    value = re.sub(r"^(?:Rp\s*|\$\s*)", "", text.strip(), flags=re.I).strip()
    if not re.fullmatch(r"\d+(?:[.,]\d+)*", value):
        return None
    if dataset == "bank":
        if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d{2})?", value):
            return None
        value = value.replace(",", "")
    elif dataset == "cord":
        # Preserve the published v1 convention: final two digits after a
        # separator indicate decimals; otherwise strip thousands separators.
        if re.search(r"[.,]\d{2}$", value):
            head, tail = value[:-3], value[-2:]
            if not re.fullmatch(r"\d+|\d{1,3}(?:[.,]\d{3})+", head):
                return None
            value = re.sub(r"[.,]", "", head) + "." + tail
        elif re.fullmatch(r"\d+|\d{1,3}(?:[.,]\d{3})+", value):
            value = re.sub(r"[.,]", "", value)
        else:
            return None
    else:
        raise ValueError(dataset)
    try:
        result = Decimal(value)
    except InvalidOperation:
        return None
    return format(result.normalize(), "f")


def bank_cases(font_dir, per_layout=12):
    """48 deterministic fictional documents; labels and balances exact cents."""
    font_dir = Path(font_dir)
    fonts = {s: ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), s)
             for s in (24, 25, 28, 32, 38, 50)}
    bold = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 38)
    rng = random.Random(SEED)
    for j, layout in enumerate(LAYOUTS):
        for n in range(per_layout):
            ident = f"{layout}-{n:02d}"
            opening = rng.randrange(200000, 900000)
            rows = []
            balance = opening
            for i in range(8):
                delta = rng.choice((-1, 1)) * rng.randrange(5000, 75000)
                balance += delta
                rows.append((f"12/{i+2:02d}", f"Transaction {i+1:02d}", delta, balance))
            money = lambda cents: f"${Decimal(cents) / 100:,.2f}"
            im = Image.new("RGB", (1240, 1550), "#fafafa")
            draw = ImageDraw.Draw(im)
            accent = ("#294966", "#075e50", "#68404d", "#51377e")[j]
            def put(x, y, msg, size=28, color="#17212b", anchor=None, font=None):
                draw.text((x, y), msg, font=font or fonts[size], fill=color, anchor=anchor)
            draw.rectangle((0, 0, 1240, 115), fill=accent)
            put(54, 30, "FICTIONAL LEDGER BANK", 50, "white")
            put(54, 142, "ACCOUNT STATEMENT | DEC 2026", 38)
            put(54, 205, f"Sample account: TEST-{n:04d}")
            put(54, 250, f"Opening balance {money(opening)}")
            label = BANK_LABELS[j].title()
            if layout == "right_header":
                draw.rounded_rectangle((640, 200, 1190, 340), radius=12, fill="#e4edf3")
                put(663, 220, label, 28)
                put(663, 270, money(balance), font=bold)
                x0, x1, y = 55, 1185, 450
            elif layout == "footer_box":
                x0, x1, y = 55, 1185, 367
                draw.rounded_rectangle((64, 1200, 1170, 1315), radius=8, fill="#dde9e0")
                put(95, 1237, label, 32)
                put(1140, 1231, money(balance), font=bold, anchor="ra")
            elif layout == "side_summary":
                x0, x1, y = 54, 800, 355
                draw.rectangle((838, 352, 1188, 700), fill="#eee4e8")
                put(860, 388, "SUMMARY", 32)
                put(860, 493, "Balance carried", 25)
                put(860, 527, "forward", 25)
                put(860, 578, money(balance), font=bold)
            else:
                x0, x1, y = 55, 1185, 500
                draw.line((55, 365, 1185, 365), fill=accent, width=3)
                put(55, 391, "Credits and debits", 28)
                put(1185, 382, f"{label}: {money(balance)}", 28, anchor="ra")
            draw.rectangle((x0, y, x1, y+54), fill=accent)
            put(x0+14, y+12, "DATE", 24, "white")
            put(x0+152, y+12, "DETAILS", 24, "white")
            put(x1-20, y+12, "AMOUNT", 24, "white", anchor="ra")
            for i, (date, desc, delta, running) in enumerate(rows):
                yy = y+72+i*67
                if i % 2 == 0:
                    draw.rectangle((x0, yy-8, x1, yy+50), fill="#e9edf1")
                put(x0+14, yy, date, 24)
                put(x0+152, yy, desc, 24)
                put(x1-20, yy, ("-" if delta < 0 else "+")+money(abs(delta)),
                    25, anchor="ra")
                if layout == "split_columns":
                    put(x1-255, yy, money(running), 24, anchor="ra")
            put(55, 1455, "Synthetic research fixture. No real customer or bank.", 24)
            yield {"id": ident, "layout": layout, "dataset": "bank",
                   "gold": amount(money(balance), "bank"), "image": im}


def cord_cases(path):
    import pyarrow.parquet as pq
    if sha(path) != CORD_SHA:
        raise ValueError("CORD parquet must match pinned original SHA-256")
    idx = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            gt = json.loads(row["ground_truth"])["gt_parse"]
            gold = amount(gt.get("total", {}).get("total_price"), "cord")
            if gold is not None:
                image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                yield {"id": str(idx), "layout": "cord_official_test", "dataset": "cord",
                       "gold": gold, "image": image}
            idx += 1
    if idx != 100:
        raise ValueError(f"expected 100 official rows; received {idx}")


def transformed(image, condition):
    image = image.copy().convert("RGB")
    image.thumbnail((1240, 1800), Image.Resampling.LANCZOS)
    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2.0))
    if condition == "lowres_jpeg":
        image = image.resize((max(1, image.width//3), max(1, image.height//3)),
                             Image.Resampling.BILINEAR)
        f = io.BytesIO()
        image.save(f, format="JPEG", quality=25)
        f.seek(0)
        return Image.open(f).convert("RGB")
    if condition != "clean":
        raise ValueError(condition)
    return image


def restore(image):
    image = image.convert("L")
    if image.width < 650:
        image = image.resize((image.width*3, image.height*3), Image.Resampling.LANCZOS)
    return ImageOps.autocontrast(image).filter(
        ImageFilter.UnsharpMask(radius=2, percent=180, threshold=4))


def extract_ocr(text, dataset):
    """Only explicit labels; optionally next line if it contains exactly one amount."""
    pattern = (r"\b(?:ending\s+balance|closing\s+balance|balance\s+carried\s+forward|balance\s+at\s+statement\s+end)\b"
               if dataset == "bank" else r"\b(?:grand\s*total|total\s*bayar|total|jumlah)\b")
    lines = text.splitlines()
    found = set()
    for i, line in enumerate(lines):
        # One line lookahead supports wrapped labels, without accepting arbitrary
        # nearby transaction lines if no label has been detected.
        for label_line in (line, line + " " + lines[i+1] if i+1 < len(lines) else line):
            if dataset == "cord" and re.search(r"\b(?:sub\s*total|subtotal|tax|change|kembali|discount|diskon)\b", label_line, re.I):
                continue
            m = re.search(pattern, label_line, re.I)
            if not m:
                continue
            tail = label_line[m.end():]
            vals = {v for x in re.findall(MONEY, tail, re.I) if (v := amount(x, dataset)) is not None}
            if len(vals) == 1:
                found.update(vals)
                break
    return next(iter(found)) if len(found) == 1 else None


def ocr(image, dataset, method):
    if method == "ocr_restored":
        image = restore(image)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    p = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6"],
                       input=buf.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=90, check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return extract_ocr(p.stdout.decode(errors="replace"), dataset)


def evaluate_case(case):
    outs = []
    for condition in CONDITIONS:
        im = transformed(case["image"], condition)
        values = {}
        for method in ("ocr_raw", "ocr_restored"):
            start = time.monotonic()
            try:
                pred = ocr(im, case["dataset"], method)
                error = False
            except (subprocess.SubprocessError, OSError):
                pred, error = None, True
            values[method] = record(case, condition, method, pred, error,
                                    time.monotonic()-start)
        a, b = values["ocr_raw"], values["ocr_restored"]
        agree = a["_prediction"] is not None and a["_prediction"] == b["_prediction"]
        values["ocr_agreement"] = record(case, condition, "ocr_agreement",
                                          a["_prediction"] if agree else None,
                                          a["error"] or b["error"], a["seconds"]+b["seconds"])
        for row in values.values():
            row.pop("_prediction")
            outs.append(row)
    return outs


def record(case, condition, method, pred, error, seconds):
    # Do not publish raw extracted values or OCR text from any real document.
    return {"id": case["id"], "dataset": case["dataset"], "layout": case["layout"],
            "condition": condition, "method": method, "_prediction": pred,
            "correct": pred == case["gold"] and pred is not None,
            "emitted": pred is not None, "error": bool(error),
            "seconds": round(seconds, 4)}


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["dataset"], "all", r["condition"], r["method"])].append(r)
        if r["dataset"] == "bank":
            groups[(r["dataset"], r["layout"], r["condition"], r["method"])].append(r)
    out = []
    for key, rows in sorted(groups.items()):
        n = len(rows)
        correct, emit, errors = (sum(r[f] for r in rows) for f in ("correct", "emitted", "error"))
        out.append(dict(zip(("dataset", "layout", "condition", "method"), key)) |
                   {"n": n, "correct": correct, "wrong": emit-correct,
                    "abstained": n-emit, "errors": errors, "accuracy": correct/n,
                    "precision": correct/emit if emit else None, "coverage": emit/n,
                    "mean_seconds": sum(r["seconds"] for r in rows)/n})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("bank", "cord"), required=True)
    p.add_argument("--cord", type=Path, default=ROOT/"data/raw/cord/test.parquet")
    p.add_argument("--font-dir", type=Path, default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT/"results/visual_benchmark.json")
    args = p.parse_args()
    start = time.monotonic()
    generator = bank_cases(args.font_dir) if args.dataset == "bank" else cord_cases(args.cord)
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(evaluate_case, generator):
            records.extend(rows)
    result = {"dataset": args.dataset, "seed": SEED, "conditions": CONDITIONS,
              "Pillow": PIL_VERSION,
              "tesseract": subprocess.check_output(["tesseract", "--version"]).decode().splitlines()[0],
              "font_sha256": {n: sha(args.font_dir/n) for n in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")}
                            if args.dataset == "bank" else None,
              "note": "Synthetic held-out layouts are a new controlled challenge, not real-world bank accuracy."
                      if args.dataset == "bank" else "Real public CORD test pages, total field only; no receipt content mirrored.",
              "summary": summarize(records),
              "records": records, "elapsed_seconds": round(time.monotonic()-start, 2)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps([r for r in result["summary"] if r["layout"]=="all"], indent=2))


if __name__ == "__main__":
    main()
