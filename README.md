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

The initial source audit validates upstream document hashes and counts. Five published synthetic bank PDFs (17 pages, 99 metadata-declared transactions), 611 annotated anonymized payslip pages (text/layout only) and 8,281 FinQA examples were acquired. Counts are **not model accuracy**. Actual model comparisons, held-out layout evaluation, OCR corruption, and robust evidence grounding will follow. Third-party raw data stays outside Git; access original sources with pinned revisions.

See `docs/datasets.md` for licensing and scope, and `results/source_audit.json` for checksums and counts.
