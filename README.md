# LedgerLens Benchmark Data

Independent research prototype for financial document AI reliability. This project is inspired by public work on bank-statement extraction but is not affiliated with Kita AI. It is not a lending or fraud decision system.

## Research question
Can evidence-linked extraction plus deterministic arithmetic detect financial-document errors without inventing transaction values?

## Reproduce the source audit

```bash
python -m pip install -r requirements.txt
python scripts/download_sources.py
python scripts/audit_sources.py
python -m unittest discover -s tests
```

The initial source audit validates upstream document hashes and counts. Five published synthetic bank PDFs (17 pages, 99 metadata-declared transactions), 611 annotated anonymized payslip pages (text/layout only) and 8,281 FinQA examples were acquired. Counts are **not model accuracy**. A preliminary Tesseract OCR corruption probe has been run (17 pages, three conditions); native text is a proxy, not transaction-level ground truth. Learned PAYSLIPS text/layout models and template-specific evidence extraction are now measured; held-out bank-layout and VLM evaluation remain future work. Redistributed synthetic bank PDFs are in `datasets/bankstatemently`; large or privacy-sensitive raw data uses pinned download instructions. Dataset folders retain attribution and licenses.

Additional CORD test and SEC quarterly archives are pinned in `results/additional_sources.json`; FATURA was blocked by HTTP 403.

Run the OCR probe with Tesseract 5 and Pillow installed: `python scripts/ocr_probe.py`. See `results/ocr_probe.json` for measured results.

Kita API sample integration research and an independent readiness guard are documented in `docs/kita-public-research.md`; 33 offline regression tests pass.

Paired OCR restoration: native-token recall improved from 33.2% to 75.6% (blur) and 5.6% to 61.6% (low-res JPEG), with no clean-recall improvement. CORD v2 official test (95 labeled receipts): exact total extraction improved from 22/95 to 24/95, with 15 vs 16 wrong emitted totals; both approaches need work. This is not production accuracy.

See `docs/datasets.md` for licensing and scope, and `results/source_audit.json` for checksums and counts.

## Run the research explorer

```bash
python -m pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:8080. Select any published synthetic statement, select a date, amount or balance cell, and inspect the corresponding PDF position. The explorer is read-only and serves only the five benchmark documents.

## Reproducible experiments

- `python scripts/statement_benchmark.py`: 97 parsed candidates / 99 declared rows; 255/255 coordinate-text matches; 57/57 consecutive balance checks. Three documents still require review, including two count discrepancies and unresolved credit-card sign interpretation. Format-specific, not held-out generalization.
- `python scripts/ocr_restore.py`: fixed image restoration comparison, native token proxy.
- `python scripts/cord_receipts.py`: real 95 labeled receipt totals, weak fixed OCR extraction.
- `python scripts/payslip_ner.py`: 485 train and 126 test annotated pages, 64,142 train tokens and 24,139 test tokens, zero document overlap. Exact span F1 0.429 → 0.489 with layout.
- `python scripts/payslip_selective.py`: separate 388/97 fit/validation split, untouched 126-page official test, threshold selection does not generalize well (test precision ~49%). Negative result retained.

The full anonymized PAYSLIPS and public FinQA splits are redistributed as `datasets/payslips/data.zip` and `datasets/finqa/data.zip` with attribution. CORD originals and SEC archives can be downloaded from pinned verified sources; no private consumer records are mirrored. Both exact dataset archives were verified against their published SHA256 after GitHub upload.

## V2 research checkpoint

- `python scripts/finqa_retrieval.py`: full public FinQA split, 6,251 train / 883 development / 1,147 test questions; source PDF-page IDs do not cross splits. Learned evidence ranking improves macro gold-row recall@5 **80.77% → 89.14%** (+8.37 percentage points, page-cluster bootstrap 95% CI +6.38 to +10.51 points); this is evidence retrieval, not answer accuracy. See `results/finqa_retrieval.json` for the full measured comparison. No VLM inference result is available yet.

The v2 controlled layout challenge is now measured on 48 independent synthetic fixtures (144 image conditions, 432 outcome flags). See [V2 report](docs/v2-research.md) and `results/visual_bank_ocr.json`. The shared local VLM harness is implemented, with real model inference blocked pending permitted checkpoint access; no invented scores.

A separate neural OCR benchmark using actual trained RapidOCR ONNX checkpoints is also measured: explicit box binding recovered 48/48 synthetic closing balances in both clean and blurred conditions, 21/48 at low resolution, no wrong emitted; the geometry method was designed with knowledge of the synthetic layout challenge and is not a blinded production result. See `results/visual_bank_rapidocr.json` and the [V2 report](docs/v2-research.md). An official PaddleOCR-VL 1.8 checkpoint has been independently downloaded and hash-verified; inference results are not yet claimed.

The verified PaddleOCR-VL source has now loaded 608 tensors in a separate local CPU runtime, and the first actual forward generated 231 tokens in 266.33 seconds, producing the correct closing balance on one synthetic image; 3/12 pilot conditions now completed on one layout, not a full score. See `results/paddlevl_acquisition.json`. An additional real U.S. Treasury PDF numerical recovery protocol uses three original reports, totaling 107 source pages and 30 preselected evaluation pages; the 180-result benchmark is complete. On 30 pages of three real public U.S. Treasury reports, RapidOCR recovered 98.25% of native numeric-token multiset occurrences on clean renderings, versus 80.63% raw Tesseract; severe low resolution collapsed both to under 4% recall. See `results/treasury_ocr.json`. This is a real financial document numeric-text proxy, not field accuracy.

Partial VLM execution records are in `results/paddlevl_bank_pilot.json` (explicitly partial until all planned cases finish).

The Paddle VLM runner supports partial checkpoints and `--resume` for long CPU runs.

A separate, completed actual VLM recognition diagnostic with known synthetic field-region crops recovered 11/12 values, 1 abstention, no wrong emissions; this is oracle localization rather than end-to-end extraction. See `results/paddlevl_oracle_crop.json`. The full-page pilot remains partial.

The research explorer includes V2 cards sourced from the committed measured result JSON. The larger real-financial oracle crop VLM-vs-Tesseract comparison is underway (50 eligible native numeric words across 25 source pages, 100 local VLM forwards planned); code `scripts/treasury_vlm_crop.py`.

Official source manifests now live in `datasets/treasury/` and `models/`. General-purpose InternVL3-1B-hf acquisition is active on its independent publisher ModelScope source; see `results/internvl_acquisition.json`. No general-model score is claimed until its weights and actual forward pass complete.
