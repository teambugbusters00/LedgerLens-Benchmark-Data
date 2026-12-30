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

This is a domain-specific, independently referenced table extraction experiment, not a production claim or human-labeled retail-bank benchmark. Results are pending the actual frozen held-out run.
