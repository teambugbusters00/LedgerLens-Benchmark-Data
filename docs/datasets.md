# Dataset register

| Source | Purpose | Status / rights |
|---|---|---|
| [Bankstatemently](https://github.com/bankstatemently/bank-statement-parsing-benchmark) | External synthetic statements, diverse formats | 5/15 published, pinned and hashed, MIT. Metadata row counts only; evaluation answers are server-side. The included example submission is illustrative, not trustworthy ground truth: its displayed example transactions do not match the current PDF text. |
| [PAYSLIPS](https://github.com/buthaya/payslips) | Income document field extraction | 485 train +126 test pages, MIT per repository; anonymized text/layout, no images. Keep raw outside repo. |
| [FinQA](https://github.com/czyssrs/FinQA) | Financial numerical reasoning, supporting evidence | 6251/883/1147 train/dev/test; authors' [dataset terms](https://finqasite.github.io/about.html) CC BY 4.0. Not a bank statement parsing dataset. |
| [FATURA](https://zenodo.org/records/10371464) | Invoice layout and OCR validation | 10,000 generated invoices, 50 templates; Both original Zenodo downloads returned HTTP 403; no data acquired. Record v1 metadata says CC BY 4.0. |
| [CORD](https://github.com/clovaai/cord) | Receipt OCR and key-value extraction | 1,000 published receipt images in v2; CC BY 4.0; pinned 100-image test parquet downloaded and counted. |
| [SEC EDGAR](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets) | Public company reporting figures | Official 2026 Q3 archive downloaded and ZIP integrity verified; corporate statements, not personal bank data. |
| [IBM AML](https://github.com/IBM-Labs/AML-Data) | Synthetic transactions for separate stress test | CDLA-Sharing-1.0 data, not document images; optional only. |
| [DocTamper](https://github.com/qcf-568/DocTamper) | Document tampering detection | Restricted to non-commercial academic research; do not redistribute or acquire without appropriate permission. |

The public Kita benchmark is a motivation, not an available research dataset: [Kita AI benchmark](https://www.kita.ai/blog/bank-statement-extraction-benchmark). Do not represent these datasets or eventual LedgerLens scores as matching their private benchmark.

## Experimental design
- Separate real/anonymized, third-party synthetic and independently generated corpora.
- Freeze document IDs, source hashes and layout-based holdouts before experiments.
- Compare native PDF/OCR, model extraction, and model extraction with deterministic validation on identical inputs.
- Treat uncertain/missing values as abstentions; report coverage, false acceptance, exact money/row accuracy, evidence localization, latency and confidence intervals.
- Never claim integrity checks prove authenticity. No redistribution of personal data or restricted documents.
