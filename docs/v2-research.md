# V2 research protocol and measured checkpoint

This is independent research, not an underwriting decision system or an official affiliation. The benchmark separates source-grounded retrieval, field extraction, and visual-model inference. The experiments do not estimate bank-wide or lender-wide performance.

## Real financial evidence retrieval (measured)

The full public [FinQA](https://github.com/czyssrs/FinQA) train/development/test splits (6,251/883/1,147 questions) are taken from the original archived release. Source PDF-page IDs are disjoint across splits. Candidate rows come only from supplied text and tables. A local BM25 baseline is compared with a learned logistic ranking model using lexical, numeric, and table-row features; three regularization values are compared on validation, after which the test is assessed once. One train gold candidate ID was not reconstructed; all development/test IDs were available.

| Metric | BM25 | Learned |
|---|---:|---:|
| Gold-row recall@5 | 80.77% | 89.14% |
| All required evidence@5 | 69.31% | 79.95% |
| MRR | 0.728 | 0.866 |
| Hit@5 | 92.15% | 97.21% |

The recall difference is +8.37 percentage points, with page-cluster bootstrap 95% CI +6.38 to +10.51 pp (380 source PDF pages; 2,000 resamples). Training had 191,354 candidate rows and 10,691 positive rows. This is retrieval, not answer correctness, OCR, or physical audit. Source reports and issuer/year grouping do not establish independent issuer-level generalization.

Reproduce: `python scripts/finqa_retrieval.py`; full output: `results/finqa_retrieval.json`.

## Controlled layout challenge (measured OCR)

A deterministic generator creates 48 **fictional** account statements, 12 each from four new layouts, with eight transactions per statement and exact closing balance in integer cents. Unlike the v1 five development PDF templates, this tests entirely different generated layout structures. These are controlled synthetic fixtures, **not real bank accounts**, and the geometry of these templates is known to the benchmark author.

All 48 documents are tested in each of three image conditions: clean, Gaussian blur radius 2, and downsample 3× JPEG quality 25. Tesseract 5.5.0 CPU runs on all 144 image conditions using raw pixels and fixed restoration; agreement is derived from those two outputs. All 432 outcome records completed with zero execution errors. Exact decimal equality is required, and abstention is counted as incorrect for overall accuracy.

| Image condition / method | Correct / 48 | Wrong emitted | Abstain |
|---|---:|---:|---:|
| Clean raw | 24 | 0 | 24 |
| Clean restored | 24 | 0 | 24 |
| Blur raw | 24 | 0 | 24 |
| Blur restored | 24 | 0 | 24 |
| Low-res raw | 13 | 2 | 33 |
| Low-res restored | 18 | 0 | 30 |
| Low-res agreement | 11 | 0 | 37 |

The raw/clean method missed every right-header and side-summary layout. It successfully extracted the 12 footer-box and 12 split-columns fixtures. The restoration helps on the low-resolution controlled sample but not the clean/blur sample. Agreement reduces coverage rather than improving correct counts; zero wrong emissions on this finite test is not guaranteed reliability.

Reproduce (requires Tesseract and DejaVu fonts): `python scripts/visual_benchmark.py --dataset bank --output results/visual_bank_ocr.json`. Full per-example outcome flags and font checksums are in the result JSON.

## Visual model comparison (planned, not scored)

`scripts/vlm_benchmark.py` implements a single local-only evaluation runner with shared fixed transformations, exact numeric comparison, abstention, error reporting, per-image timing and resumable outputs. The adapter/strict-output-parser tests are exercised, but no pretrained VLM forward pass has completed in this environment.

| Model | Source and pinned revision | Scope |
|---|---|---|
| SmolVLM 256M | [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` | General-purpose |
| SmolVLM 2.2B | [HuggingFaceTB/SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct), `bb436dc36521da6d8cf80a8fdeb12e6b2e323f81` | General-purpose |
| Donut CORD | [NAVER CLOVA](https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2), `8003d433113256b4ce3a0f5bf604b29ff78a7451` | Specialized on CORD, valid in-domain comparison only |

Model references: [SmolVLM official guide](https://huggingface.co/blog/smolvlm), [Donut documentation](https://huggingface.co/docs/transformers/en/model_doc/donut). No claims excluding pretraining overlap.

Run with authorized, independently acquired local checkpoint snapshots and a compatible Transformers 4.x + PyTorch >=2.6 environment (actual package versions and checkpoint file hashes recorded). The runner disables remote model access and remote code; it does not download checkpoints or call remote inference. SmolVLM requires safetensors; the original pinned Donut release uses restricted weights-only PyTorch loading. Choose device and compatible precision for the machine.

```bash
python scripts/vlm_benchmark.py --model smol256 --snapshot /path/to/pinned/snapshot --dataset bank --device cpu --dtype bfloat16 --output results/vlm_smol256_bank.json
python scripts/vlm_benchmark.py --model donut --snapshot /path/to/pinned/snapshot --dataset cord --device cpu --dtype float32 --output results/vlm_donut_cord.json
```

CORD is the official real public 100-image split and its pinned SHA256; its raw images are not redistributed. Use an already permitted local archive at `data/raw/cord/test.parquet` or specify `--cord`. Only valid monetary labels participate; model outputs and source scans are not published. All models, including OCR baselines, should be run on identical selected cases, separately by condition. Donut cannot be run as a bank-question-answering model. Distinguish model errors from abstentions.

**Current blocker:** environment policy blocked the earlier Hugging Face weight transfer, and the original local CORD image cache was lost after a cloud reconnect. No VLM accuracy, latency or head-to-head scores are available. Checkpoints are not rehosted or mirrored. The actual FinQA and bank OCR results above remain reproducible from the repository and local dependencies.
