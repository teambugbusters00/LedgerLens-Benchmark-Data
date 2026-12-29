# LedgerLens preliminary experimental report

## Question
Can non-generative restoration, layout-aware learning, explicit source coordinates and deterministic validation improve financial-document reliability without silently filling missing evidence?

## Results (independent benchmarks; each measures a distinct capability)

| Experiment | Baseline | Proposed | Limitations |
|---|---:|---:|---|
| Bank PDF OCR, native numeric token recall, blur | 33.2% | 75.6% | Five external synthetic PDFs, 17 pages, proxy only |
| Bank PDF OCR, low-res JPEG | 5.6% | 61.6% | Fixed filter; no held-out layout |
| CORD exact receipt total (95 labeled real receipts) | 22/95 | 24/95 | Wrong emissions 15→16; not a strong production method |
| PAYSLIPS held-out exact BIO entity-span F1 | 0.429 | 0.489 | Annotated text/layout provided, not image OCR |
| PAYSLIPS selective prediction, test entity-token precision | 49.10% | 49.35% | Validation precision ~87.7%, severe transfer gap; threshold did not solve reliability |

The native statement parser found 97 row candidates versus 99 declared by third-party metadata. 255 amount/date/balance evidence boxes recovered corresponding source text, and 57 consecutive balance transitions reconciled. Three documents require review; this is not 97/99 ground-truth extraction accuracy because upstream row labels are withheld. Multi-account and ambiguous direction safety are explicit. The explorer makes it possible to inspect each extracted amount in context.

Kita's public docs already describe deterministic arithmetic, risk signals and evidence tracing. The project is an independent test harness, not a replacement for or evaluation of Kita's private model. The sample API client motivates offline readiness checks, not a diagnosed production bug. No commercial borrowing decisions are made.

Next research: acquire licensed genuine anonymized bank documents with human-validated row/field annotations, preregister unseen layouts, compare vision models using exact field/row/evidence metrics, and test calibrated rejection against document groups. Report costs and confidence intervals at the document level rather than over treating dependent rows as independent.
