"""Independent evidence retrieval evaluation on the public FinQA document splits.

No gold row strings, original retriever outputs or answers enter the feature matrix.
The gold IDs are used for training labels and offline evaluation only.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression


TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?%?")
STOP = {"a", "an", "the", "of", "in", "to", "for", "is", "was", "were",
        "what", "which", "how", "and", "did", "on", "by", "from", "as", "at", "be"}


def tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


def candidates(document):
    """Stable evidence IDs matching public FinQA annotations."""
    text = document["pre_text"] + document["post_text"]
    out = [(f"text_{i}", line, "") for i, line in enumerate(text)]
    header = document["table"][0] if document["table"] else []
    for i, row in enumerate(document["table"]):
        if not row:
            continue
        title = row[0]
        fields = [f"{h} {v}" for h, v in zip(header[1:], row[1:])]
        out.append((f"table_{i}", " ".join([title, *fields]), title))
    return out


def matrix(document):
    rows = candidates(document)
    if not rows:
        return rows, np.zeros((0, 10))
    query = tokens(document["qa"]["question"])
    qset = set(query)
    qnums = {t for t in qset if t[0].isdigit()}
    qbig = set(zip(query, query[1:]))
    toks = [tokens(x[1]) for x in rows]
    freq = Counter(t for row in toks for t in set(row))
    n = len(toks)
    idf = {t: math.log(1 + (n - v + .5) / (v + .5)) for t, v in freq.items()}
    avg = max(1, sum(map(len, toks)) / n)
    qw = sum(idf.get(t, 0.) for t in qset) or 1.
    fx = []
    for (key, _, title), row in zip(rows, toks):
        counts = Counter(row)
        hit = qset & counts.keys()
        bm = sum(idf[t] * counts[t] * 2.2 /
                 (counts[t] + 1.2 * (.25 + .75 * len(row) / avg))
                 for t in hit)
        rowbig = set(zip(row, row[1:]))
        num = {t for t in counts if t[0].isdigit()}
        fx.append([bm, sum(idf[t] for t in hit) / qw,
                   len(hit) / max(1, len(qset)),
                   len(qbig & rowbig) / max(1, len(qbig)),
                   len(qnums & num) / max(1, len(qnums)),
                   len(set(tokens(title)) & qset) / max(1, len(qset)),
                   math.log1p(len(row)), math.log1p(len(num)),
                   float(key.startswith("table_")), float(bool(qnums))])
    return rows, np.array(fx, dtype=np.float64)


def load(path):
    with zipfile.ZipFile(path) as z:
        return {s: json.load(z.open(f"dataset/{s}.json"))
                for s in ("train", "dev", "test")}


def document_group(row):
    return row["filename"]


def prepare(data):
    examples = []
    missing = 0
    for d in data:
        rows, x = matrix(d)
        keys = [r[0] for r in rows]
        gold = set(d["qa"]["gold_inds"])
        missing += len(gold - set(keys))
        if not gold or not keys:
            continue
        y = np.asarray([int(k in gold) for k in keys], dtype=np.int8)
        examples.append((document_group(d), d["id"], keys, gold, x, y))
    return examples, missing


def evaluate(examples, model=None, k=5):
    records = []
    for group, ident, keys, gold, features, _ in examples:
        scores = features[:, 0] if model is None else model.decision_function(features)
        ranks = [keys[i] for i in sorted(range(len(keys)), key=lambda i: (-scores[i], keys[i]))]
        hit = gold & set(ranks[:k])
        records.append((group, ident, len(hit) / len(gold),
                        float(gold <= set(ranks[:k])),
                        next((1 / (i + 1) for i, row in enumerate(ranks) if row in gold), 0.),
                        float(bool(hit))))
    return records


def summarize(records):
    arr = np.array([r[2:] for r in records])
    return {"questions": len(records), "gold_recall_at_5": float(arr[:, 0].mean()),
            "all_evidence_at_5": float(arr[:, 1].mean()),
            "mrr": float(arr[:, 2].mean()), "hit_at_5": float(arr[:, 3].mean())}


def paired_bootstrap(baseline, model, seed=47, trials=2000):
    assert [r[:2] for r in baseline] == [r[:2] for r in model]
    groups = {}
    for b, m in zip(baseline, model):
        groups.setdefault(b[0], []).append(m[2] - b[2])
    totals = np.asarray([sum(v) for v in groups.values()])
    sizes = np.asarray([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(trials):
        ix = rng.integers(0, len(groups), len(groups))
        values.append(totals[ix].sum() / sizes[ix].sum())
    return {"unit": "source PDF page", "groups": len(groups), "trials": trials,
            "mean_difference": float(totals.sum() / sizes.sum()),
            "ci95_percentile": [float(x) for x in np.percentile(values, [2.5, 97.5])]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("datasets/finqa/data.zip"))
    p.add_argument("--output", type=Path, default=Path("results/finqa_retrieval.json"))
    args = p.parse_args()
    start = time.monotonic()
    data = load(args.archive)
    groups = {s: {document_group(r) for r in rows} for s, rows in data.items()}
    overlaps = {f"{a}_{b}": len(groups[a] & groups[b])
                for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    if any(overlaps.values()):
        raise ValueError(f"Source PDF page overlaps: {overlaps}")
    train, miss_train = prepare(data["train"])
    dev, miss_dev = prepare(data["dev"])
    x, y = np.vstack([e[4] for e in train]), np.concatenate([e[5] for e in train])
    options = []
    for c in (.1, 1., 10.):
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=47)
        model.fit(x, y)
        metrics = summarize(evaluate(dev, model))
        options.append((metrics["gold_recall_at_5"], c, model, metrics))
    selected = max(options, key=lambda o: (o[0], -o[1]))
    # Test features and labels are not consulted until hyperparameter selection.
    test, miss_test = prepare(data["test"])
    base_test = evaluate(test)
    model_test = evaluate(test, selected[2])
    result = {
        "task": "retrieve annotated financial evidence rows, not answer generation or extraction",
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "split_counts": {s: len(v) for s, v in data.items()},
        "distinct_source_pdf_pages": {s: len(v) for s, v in groups.items()},
        "source_pdf_page_overlap": overlaps,
        "missing_gold_candidate_ids": {"train": miss_train, "dev": miss_dev, "test": miss_test},
        "training_candidate_rows": int(len(y)), "positive_rows": int(y.sum()),
        "development": {"bm25": summarize(evaluate(dev)),
                        "ranker_candidates": [{"C": o[1], **o[3]} for o in options]},
        "selected_C": selected[1],
        "test": {"bm25": summarize(base_test), "learned": summarize(model_test)},
        "paired_bootstrap_recall_at_5": paired_bootstrap(base_test, model_test),
        "limitations": ["Candidate rows from provided text and table representation, not native PDF OCR.",
                        "Document page disjointness does not imply issuer or year disjointness.",
                        "Coverage of evidence does not establish answer correctness.",
                        "Pretrained model comparisons are not part of this experiment."],
        "elapsed_seconds": round(time.monotonic() - start, 3)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
