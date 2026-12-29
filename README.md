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

The initial source audit validates upstream document hashes and counts. Five published synthetic bank PDFs (17 pages, 99 metadata-declared transactions), 611 annotated anonymized payslip pages (text/layout only) and 8,281 FinQA examples were acquired. Counts are **not model accuracy**. A preliminary Tesseract OCR corruption probe has been run (17 pages, three conditions); native text is a proxy, not transaction-level ground truth. Actual learned-model comparisons, held-out layout evaluation and evidence grounding remain future work. Redistributed synthetic bank PDFs are in `datasets/bankstatemently`; large or privacy-sensitive raw data uses pinned download instructions. Dataset folders retain attribution and licenses.

Additional CORD test and SEC quarterly archives are pinned in `results/additional_sources.json`; FATURA was blocked by HTTP 403.

Run the OCR probe with Tesseract 5 and Pillow installed: `python scripts/ocr_probe.py`. See `results/ocr_probe.json` for measured results.

Kita API sample integration research and an independent readiness guard are documented in `docs/kita-public-research.md`; 24 offline regression tests pass.

Paired OCR restoration: native-token recall improved from 33.2% to 75.6% (blur) and 5.6% to 61.6% (low-res JPEG), with no clean-recall improvement. CORD v2 official test (95 labeled receipts): exact total extraction improved from 22/95 to 24/95, with 15 vs 16 wrong emitted totals; both approaches need work. This is not production accuracy.

See `docs/datasets.md` for licensing and scope, and `results/source_audit.json` for checksums and counts.
