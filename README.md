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

The initial source audit validates upstream document hashes and counts. Five published synthetic bank PDFs (17 pages, 99 metadata-declared transactions), 611 annotated anonymized payslip pages (text/layout only) and 8,281 FinQA examples were acquired. Counts are **not model accuracy**. A preliminary Tesseract OCR corruption probe has been run (17 pages, three conditions); native text is a proxy, not transaction-level ground truth. Learned PAYSLIPS text/layout models and template-specific evidence extraction are now measured; V2 evaluates additional controlled layouts, actual neural OCR and actual VLM inference. Redistributed synthetic bank PDFs are in `datasets/bankstatemently`; large or privacy-sensitive raw data uses pinned download instructions. Dataset folders retain attribution and licenses.

Additional CORD test and SEC quarterly archives are pinned in `results/additional_sources.json`; FATURA was blocked by HTTP 403.

Run the OCR probe with Tesseract 5 and Pillow installed: `python scripts/ocr_probe.py`. See `results/ocr_probe.json` for measured results.

Kita API sample integration research and an independent readiness guard are documented in `docs/kita-public-research.md`; See the regression tests for the current verified test suite.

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

## V3 — independently referenced full-page financial extraction

[Research report](docs/v3-full-table.md) · [Verified measurements](results/dts_v3.json) · [Pinned source manifest](datasets/treasury-dts-v3/source-manifest.json)

12 held-out official U.S. Treasury Daily Treasury Statements (48 complete PDF pages, 2,150 category rows, 6,450 reference monetary cells). Exact normalized label matching is primary.

- RapidOCR spatial: 6,209/6,450 correct clean fields (96.26% recall), 83.79% precision; 1,201 wrong/unpaired emissions.
- Tesseract spatial: 5,076 correct (78.70% recall), 98.18% precision. Compared with naive last-three binding, 35 more correct and 36 fewer wrong emissions.
- OCR agreement: 4,944 correct (76.65% recall), 96.58% precision, 175 wrong/unpaired emissions. Secondary fuzzy-label scoring: 5,119 correct, zero observed wrong clean emissions (79.36% recall) and 3,152 correct, zero observed wrong moderate emissions (48.87% recall).
- Severe degradation: all raster methods abstained; 0% recall. No complete document was exactly reconstructed. This is a government cash-table benchmark, not retail bank-account data or a direct comparison with Kita.

The frozen 12-date run completed on CPU with 408 measurements, pinned official PDF/API hashes, and all failures retained. [Reproducible run](https://github.com/teambugbusters00/LedgerLens-Benchmark-Data/actions/runs/52762928335).

## V2 research results

| Experiment | Measured finding | Scope |
|---|---|---|
| [FinQA evidence ranking](results/finqa_retrieval.json) | 80.77% → 89.14% gold-row recall@5 (+8.37 pp, 95% CI +6.38 to +10.51) | Real public 1,147-question test; retrieval, not answer accuracy |
| [Controlled OCR](results/visual_bank_ocr.json) | Tesseract raw/restored low-res 13/48 → 18/48 correct | Fictional 48-document four-layout challenge |
| [RapidOCR neural OCR](results/visual_bank_rapidocr.json) | Spatial binding: clean and blur 48/48; low-res 21/48; zero wrong outputs | Same controlled fixtures; binding rules informed by prior errors |
| [Treasury OCR](results/treasury_ocr.json) | RapidOCR 98.25% vs raw Tesseract 80.63% clean numeric-token recall; severe low-res all <4% | 30 selected real public financial report pages; native token proxy |
| [Paddle VLM, oracle synthetic regions](results/paddlevl_oracle_crop.json) | 11/12 exact, one abstention, zero wrong | Known target-field crop, not localization |
| [Paddle VLM, oracle real financial regions](results/treasury_vlm_crop.json) | Clean 50/50 vs Tesseract 45/50 (paired +10 pp, 95% CI +4 to +18); severe low-res both 0/50, Paddle 18 wrong emissions | 50 eligible native token crops from 25 real Treasury pages, 100 actual VLM generations |
| [InternVL3, real financial oracle crops](results/internvl_treasury.json) | Clean 50/50; severe low-res 0/50 with 50 wrong emissions (no abstention) | 100 actual CPU generations; identity-matched source/crop IDs, not pixel-identical or field localization |
| [Paddle VLM, full-page pilot](results/paddlevl_bank_pilot.json) | 10/12 exact, two abstentions, zero wrong outputs (all 12 conditions measured) | Four fictional layouts; OCR prompt on entire image, not complete layout pipeline |

Official PaddleOCR-VL 0.9B and InternVL3-1B-hf checkpoints were downloaded and hash-verified; actual CPU inference is recorded. The fourth InternVL3 run completed 100 real Treasury oracle-crop generations (50 clean, 50 degraded); on severe low-resolution inputs it emitted 50 incorrect values and never abstained. Synthetic comparative inference was skipped because fonts differed. SmolVLM/Donut remain unmeasured. Prior acquisition failures remain documented. See [model provenance](models/README.md), [research report](docs/v2-research.md) and executable scripts for local acquisition, reproducibility and limitations.

The result JSON contains per-example outcomes, timings, errors, source hashes and explicit status. The local explorer shows measured results, not fabricated projections. Model weights and sensitive raw datasets are not mirrored.
