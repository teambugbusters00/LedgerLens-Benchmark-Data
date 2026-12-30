# V3 — full-page Treasury cash-table extraction

This next research tier measures complete row/field extraction from actual public U.S. Treasury Daily Treasury Statements, Table II, instead of supplied single-word crops. The publisher provides a separately published machine-readable API reference for the same dates. These are government cash transaction-category summaries (rounded in millions), not retail bank statements or individual customer transactions. Do not compare directly against Kita's retail-bank statement benchmark.

## Frozen research split

- Development: 2025-05-29, excluded from the held-out result. Coordinate priors and segmentation were developed on that report.
- Held-out: 12 report dates across 2024–2026, 48 complete PDF pages, 2,150 official TGA transaction-category rows and 6,450 amount cells from the Treasury API.
- Exact public publisher PDF/API URLs and SHA256 digests: [source manifest](../datasets/treasury-dts-v3/source-manifest.json). No raw financial documents or data are rehosted here. The dataset is published by the U.S. Department of the Treasury, not a bank.
- [Official DTS dataset and documentation](https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/deposits-and-withdrawals-of-operating-cash/); [API documentation](https://fiscaldata.treasury.gov/api-documentation/).

## Methods

Full PDF-page input, clean raster (240 dpi), moderate (150 dpi compressed) and severe (75 dpi compressed) conditions; native PDF word baseline separately marked. Independent Tesseract and verified official RapidOCR publisher-bundled ONNX weights run local CPU inference. Segment the deposits/withdrawals table by observable headers, bind row labels and three monetary columns using a fixed layout prior, and compare naive last-three-number binding against explicit position binding. A selective agreement method emits a value only when independent engines agree and row geometry and label agree. Each method can abstain; no reference amount is accessible during extraction. Native PDF is not consulted for any raster prediction.

Scoring: exact normalized label and side, one-to-one mapping independent of amounts; fuzzy label matching at >=0.90 reported separately. Row exactness requires all three amount fields to be correct. Field precision, recall, emitted coverage, wrong emissions, unpaired rows, abstentions, document-perfect rate and OCR execution errors are separately reported. All selected dates and failures are retained. Source hashes are pinned before the held-out run, and sample evidence coordinates are exported for inspection. No model training or threshold tuning on held-out data.

Run:
`python scripts/dts_full_table.py --root /path/to/cache --source-manifest datasets/treasury-dts-v3/source-manifest.json --output results/dts_v3.json --workers 2`

This is a domain-specific, independently referenced table extraction experiment, not a production claim or human-labeled retail-bank benchmark. The frozen held-out run completed successfully.


## Measured results — strict label matching (primary)

| Condition | Method | Correct / 6,450 | Wrong emissions | Field recall | Field precision | Exact 3-field rows / 2,150 |
|---|---|---:|---:|---:|---:|---:|
| clean | agreement_spatial | 4,944 | 175 | 76.65% | 96.58% | 1,149 |
| clean | rapidocr_last3 | 6,209 | 1,201 | 96.26% | 83.79% | 2,055 |
| clean | rapidocr_spatial | 6,209 | 1,201 | 96.26% | 83.79% | 2,055 |
| clean | tesseract_last3 | 5,041 | 130 | 78.16% | 97.49% | 1,185 |
| clean | tesseract_spatial | 5,076 | 94 | 78.70% | 98.18% | 1,185 |
| moderate | agreement_spatial | 3,078 | 74 | 47.72% | 97.65% | 652 |
| moderate | rapidocr_last3 | 6,138 | 1,205 | 95.16% | 83.59% | 1,977 |
| moderate | rapidocr_spatial | 6,151 | 1,191 | 95.36% | 83.78% | 1,977 |
| moderate | tesseract_last3 | 2,927 | 370 | 45.38% | 88.78% | 650 |
| moderate | tesseract_spatial | 2,963 | 333 | 45.94% | 89.90% | 650 |
| native | native_last3 | 6,373 | 0 | 98.81% | 100.00% | 2,121 |
| native | native_spatial | 6,373 | 0 | 98.81% | 100.00% | 2,121 |
| severe | agreement_spatial | 0 | 0 | 0.00% | — | 0 |
| severe | rapidocr_last3 | 0 | 0 | 0.00% | — | 0 |
| severe | rapidocr_spatial | 0 | 0 | 0.00% | — | 0 |
| severe | tesseract_last3 | 0 | 0 | 0.00% | — | 0 |
| severe | tesseract_spatial | 0 | 0 | 0.00% | — | 0 |


All 12 dates completed, with 408 method/condition/matching records, 34 aggregate groups and zero OCR execution errors. No method reconstructed a complete document exactly. Native text baseline has zero wrong emissions but misses 77 reference values, demonstrating the remaining layout/extraction ceiling. RapidOCR spatial recovered 6,209/6,450 clean values, but emitted 1,201 incorrect or unpaired values: 14 matched-label wrong amounts and 1,187 amounts from unmatched predicted rows. Over-emission (7,410 values for 6,450 targets) is not higher accuracy.

The spatial binder improves Tesseract over last-three-number binding: clean +35 correct and −36 wrong emissions; moderate +36 correct and −37 wrong emissions. Agreement improves RapidOCR's clean precision at a recall cost, with no matched-label wrong amounts under strict matching, but 175 unmatched emissions; it is not zero-error end-to-end. Under severe degradation all raster methods abstain rather than output values; zero recall and undefined precision, not 100% accuracy.

## Secondary, high-threshold fuzzy label matching

| Condition | Method | Correct / 6,450 | Wrong emissions | Field recall | Field precision |
|---|---|---:|---:|---:|---:|
| clean | agreement_spatial | 5,119 | 0 | 79.36% | 100.00% |
| clean | rapidocr_spatial | 6,427 | 983 | 99.64% | 86.73% |
| clean | tesseract_spatial | 5,134 | 36 | 79.60% | 99.30% |
| moderate | agreement_spatial | 3,152 | 0 | 48.87% | 100.00% |
| moderate | rapidocr_spatial | 6,329 | 1,013 | 98.12% | 86.20% |
| moderate | tesseract_spatial | 3,184 | 112 | 49.36% | 96.60% |

Agreement emitted 5,119 correct clean and 3,152 correct moderate amounts with zero wrong emissions **under fuzzy matching only**. It misses 1,331 and 3,298 reference fields, respectively; strict matching above is the primary result. Fuzzy labels are a scoring sensitivity analysis, not a different extraction model or proof of semantic correctness. Zero observed wrong emissions is not a guarantee of zero future errors.

## Interpretation and next research hypothesis

The most important failure is table-boundary/row inclusion: under fuzzy matching, RapidOCR still produces 324 unmatched rows on clean and moderate input despite recovering nearly all reference labels. A constrained table-end and category/header detector could reduce spurious rows; test it on development reports first and freeze a disjoint new date/layout split before evaluating. Avoid claiming a new independent test from optimizing this now-revealed holdout. No individual bank-account data, transaction-level reconciliation, lending decisions, or direct Kita benchmark equivalence are demonstrated. No confidence intervals treating correlated fields as independent are reported.

## Artifact provenance

- [Full measured records and evidence examples](../results/dts_v3.json) (minified, lossless JSON; SHA256 `fff7794ff675d60563aae3382ab9b07c5636356340a67b03159c029de7c911c4`).
- [GitHub Actions run 52762928335](https://github.com/teambugbusters00/LedgerLens-Benchmark-Data/actions/runs/52762928335), free hosted CPU, 1,152.46 seconds measured benchmark runtime.
- Original artifact ZIP SHA256 `dc3c35174e205ccadd2568121ab9f639299bd3fa6a5fe7eeaa038a63a3ca80b9`. Verified against GitHub's artifact digest.
- Verified all 12 source hash records match the pre-pinned manifest; rows, fields, 408 unique date/method/matching records and aggregate arithmetic checked; runtime and weight fingerprints are included in JSON. Four extraction invariants passed in CI.
