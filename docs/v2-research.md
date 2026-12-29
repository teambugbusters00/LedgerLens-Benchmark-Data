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

## Independent neural OCR model (measured)

An official [RapidOCR PyPI wheel](https://pypi.org/project/rapidocr/3.9.2/) bundles publisher-supplied trained ONNX weights; the [installation documentation](https://github.com/RapidAI/RapidOCRDocs/blob/main/docs/install_usage/rapidocr/install.en.md) confirms bundled detection, recognition and orientation models. These are genuine neural OCR models, **not VLMs**. No weights are redistributed by LedgerLens. Model files are pinned by actual SHA-256 in the output (PP-OCRv6 detection and recognition plus orientation classifier); runtime versions and per-image timings are recorded. All 144 image conditions ran, with three extraction outcomes each, zero execution errors. An explicit spatial amount binding is compared with reading-line parsing on the same neural OCR output.

| Condition | Neural OCR, line parser correct / wrong | Neural OCR + box binding correct / wrong | Agreement correct / wrong |
|---|---:|---:|---:|
| Clean | 24 / 12 | 48 / 0 | 24 / 0 |
| Blur | 24 / 12 | 48 / 0 | 24 / 0 |
| Low-res JPEG | 16 / 5 | 21 / 0 | 16 / 0 |

Each condition has 48 examples; remaining outcomes are abstentions. The box method benefits from explicit labels and their spatial separation in these synthetic layouts. Importantly, the geometry design was informed by the earlier Tesseract layout failures, so this is an **exploratory controlled evaluation**, not a blinded held-out test of the binding rules. Zero wrong emissions on this sample is not guaranteed reliability. Low resolution remains a meaningful weakness (27/48 abstentions with box binding). The neural OCR checkpoint itself was not trained on these fixtures.

Reproduce in a separate CPU environment, using `requirements-rapidocr.txt` in addition to the Pillow dependency. `python scripts/rapidocr_benchmark.py --dataset bank --workers 3 --output results/visual_bank_rapidocr.json`. Full outcome flags, per-layout breakdown, model digests and timing are in the result JSON. The result uses the same image transformation and fixed 48 bank fixtures as the Tesseract test.

## Independent official VLM acquisition

[PaddlePaddle's official PaddleOCR-VL 1.8 documentation](https://github.com/paddlepaddle/paddleocr/blob/main/docs/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.en.md) supplies a direct [BOS model archive](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PaddleOCR-VL-1.8_infer.tar), independent from the previously attempted Hugging Face SmolVLM and Donut checkpoints. Original tar downloaded in full: 1,930,455,040 bytes; MD5 `4e62469079a494feef6912fd482c0d1e` matches publisher header; measured archive SHA256 `d005ad7aa332788b8d0b8ca9bba3a65d026f0a201abb8caf95f6a3dd2abea7b3`, extracted `model.safetensors` SHA256 `f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61`. The 0.9B VLM acquisition and first actual forward pass are verified (see later execution checkpoint). No weights are committed to GitHub.


The native Paddle CPU backend exhausted this machine's available memory while loading weights and exited 137, without a forward pass. The official Transformers local-region API was installed separately from the publisher-approved CPU PyTorch wheels and Transformers PyPI runtime. The same BOS snapshot successfully loaded all 608 tensors in 26.34 seconds on CPU, bfloat16, with memory-efficient local loading; no remote code or inference endpoint. Compatibility warnings were retained: a rope-parameter config key and different embedding/output tensors that the loader did not tie. A first actual full-page forward pass has now completed; see the execution checkpoint below. See `results/paddlevl_acquisition.json` and `scripts/paddle_vlm_benchmark.py`. The adapter uses a single-region `OCR:` prompt on full-page images, not a substitute for the complete PaddleOCR layout pipeline.

For an authorized local run, follow the [official PyTorch CPU installation instructions](https://pytorch.org/get-started/previous-versions/) for PyTorch 2.9.1 and torchvision 0.24.1, then install Transformers 5.25.0, accelerate and compatible dependencies. The actual environment records the checkpoint and package versions. Do not use a remote service for these tasks.

```bash
python scripts/paddle_vlm_benchmark.py --root /path/to/PaddleOCR-VL-1.8_infer --dataset bank --per-layout 1 --dtype bfloat16 --threads 3 --output results/paddlevl_bank_pilot.json
```

A full `--per-layout 12` execution covers all 48 synthetic pages; omit that option for the same full set. The pilot is a diagnostic, not broad inference coverage.

## External real public financial reports (source audit)

Three original U.S. Treasury Monthly Treasury Statements from [the Treasury publication archive](https://fiscal.treasury.gov/accounting/monthly-treasury-statement/previous) were downloaded and digest-verified: [January 2002](https://fiscal.treasury.gov/system/files/files/reports-statements/mts/mts0102.pdf) (32 pages), [March 2015](https://fiscal.treasury.gov/system/files/files/reports-statements/mts/mts0315.pdf) (36), and [October 2024](https://fiscal.treasury.gov/system/files/files/reports-statements/mts/mts1024.pdf) (39). The overall source set is 107 pages. Ten evenly spaced pages from each original PDF, excluding the initial cover/index pages, form a pre-specified 30-page evaluation. It uses actual public government financial figures, not synthetic content, with controlled rendering/degradation and native PDF numeric-token multisets as a proxy, not hand-labeled financial cell values. The clean and low-resolution run compares Tesseract raw/restored and RapidOCR. Only source hashes, counts and numeric recovery summaries are retained. The complete measured results are below. `scripts/treasury_ocr.py` contains the pinned URLs/digests and executable experiment; source PDFs are not rehosted.


### First actual VLM execution (partial, not a score)

The memory-efficient CPU backend generated **231 tokens in 266.33 seconds** on the first whole-page synthetic right-header statement and emitted the exact closing balance. No execution error, no generation cap reached. This is one image condition out of a fixed 12-condition pilot and does not establish overall accuracy, robustness or generalization. CPU timing was measured while other benchmark work was running. The full-page benchmark is computationally slow (the first observed forward took about 4.4 minutes). Current partial outcomes: `results/paddlevl_bank_pilot.json`; result status is explicitly partial, not completed. The prior no-score statements refer to earlier checkpoints.


### Real Treasury document results (completed)

All 30 pre-selected real financial report pages ran in both clean and deliberately severe low-resolution JPEG conditions for three OCR methods, producing 180 records with zero execution errors. The reference contains 5,700 numeric word tokens; matching is signed exact-string multiset equality after removing thousands separators, not a cell-level or semantic value test. It can include dates, page numbers and report totals. No manual independent ground truth or transaction accuracy is implied.

| Condition | Method | Matched / 5,700 | Micro recall | Micro precision |
|---|---|---:|---:|---:|
| Clean | RapidOCR | 5,600 | 98.25% | 98.57% |
| Clean | Tesseract raw | 4,596 | 80.63% | 81.93% |
| Clean | Tesseract restored | 4,319 | 75.77% | 80.58% |
| Severe low-res JPEG | RapidOCR | 131 | 2.30% | 24.76% |
| Severe low-res JPEG | Tesseract raw | 14 | 0.25% | 33.33% |
| Severe low-res JPEG | Tesseract restored | 174 | 3.05% | 38.41% |

Clean RapidOCR per-report recall: 97.19% (2002), 98.69% (2015), 99.02% (2024). Clean Tesseract raw: 78.94%, 82.91%, 79.69%. The clean neural OCR improves over the simple OCR baselines on these selected real PDF renderings. But all systems fail under severe controlled downsampling; even the best low-res recall is just 3.05%. Clean recognition is not robustness, and low-quality inputs should be rejected for manual review. Only three source reports were evaluated and no population confidence interval is claimed. Original financial documents are digital PDFs rendered to images, not original customer scans.

Reproduce with the three pinned official PDFs in a local folder and the RapidOCR CPU dependency set plus PyMuPDF and Tesseract: `python scripts/treasury_ocr.py --root /path/to/treasury --workers 2 --output results/treasury_ocr.json`. Output includes all paired per-page counts, per-report breakdown, digests, runtime and errors. No source document text or recalled values are republished.

The long-running local PaddleOCR-VL runner writes a partial outcome after each image and supports `--resume` with strict checkpoint and configuration identity. This allows an interrupted run to continue from its actual prior results without inventing measurements.


### Actual VLM oracle-region diagnostic (completed)

A separate diagnostic supplies the four predefined synthetic field-region bounds to the model rather than asking it to locate the field across the page. The same official PaddleOCR-VL 0.9B checkpoint and local CPU Transformers backend ran 12 actual model generations (one document per layout, each with three image conditions).

| Condition | Correct / 4 | Wrong emitted | Abstained |
|---|---:|---:|---:|
| Clean | 3 | 0 | 1 |
| Blur | 4 | 0 | 0 |
| Severe low resolution | 4 | 0 | 0 |

Total: 11/12 correct, 1 abstention, zero wrong emitted, zero execution errors. Recognition on a supplied field region is much simpler than whole-page extraction; it cannot establish field localization, production bank accuracy, or the robustness of automatic crop selection. This intentionally small diagnostic motivates a larger real-financial oracle token test; it does not replace the full-page pilot. Reproduce: `python scripts/paddle_oracle_crop.py --root /path/to/PaddleOCR-VL-1.8_infer --output results/paddlevl_oracle_crop.json`.

Whole-page pilot progress: 3 of 12 intended image conditions have actually completed, all three from the same right-header fixture (clean, blur, low-resolution), all exact closing balances. The observed times are 266.33s, 207.77s and 59.03s, respectively. All generation caps were unhit and no errors were reported. Remaining layout families are not yet scored; do not convert this partial result to an accuracy claim.


### Real-financial VLM recognition protocol (active)

On the original 30 preselected U.S. Treasury report pages, a fixed selection rule takes up to two evenly spaced comma-grouped numeric words per page, using the native word boxes for **oracle localization**. Five pages had no eligible numeric words; the selected set is 50 numeric tokens across 25 source pages. Each crop is obtained after whole-page rendering/degradation, padded and upscaled by a fixed policy, with the same pixels given to Tesseract (single-line mode) and the actual local PaddleOCR-VL model. There are 100 intended model forward calls and 100 paired OCR comparisons (200 outcome records). Token strings are exact signed native-PDF text references, not independently audited financial fields. These are genuine published financial-document pages, not synthetic content, but the token locations are supplied to each system. The result is not end-to-end extraction.

The experiment saves checkpointed outcomes during execution. No final comparison is claimed yet. Its source is `scripts/treasury_vlm_crop.py`; preselected URLs/digests and page choices are inherited from `treasury_ocr.py`. Final scores and page-cluster bootstrap comparisons will be published when all outcomes finish.

### Evidence explorer

The local research explorer now presents the v2 measured JSON outputs, including the external Treasury numeric-text results, real FinQA retrieval, synthetic closing-balance comparison, and explicitly labeled VLM partial/region statuses. The transaction evidence viewer remains unchanged. Run `python server.py` to inspect the cards locally.


Current checked-in progress snapshots (not final metrics): full-page VLM pilot has 4/12 measured conditions; the larger real oracle-token run has 28/200 paired outcomes (14 actual VLM generations), no errors reported so far. The local explorer shows the execution status. No overall score will be advertised until the planned set is complete.


### Independent general-purpose VLM source (acquisition only)

The official [OpenGVLab ModelScope repository](https://www.modelscope.cn/models/OpenGVLab/InternVL3-1B-hf) was reachable and its publisher API returned exact git revision `567862f4e02d0229cbc04febd35f78b6a4cd97c9` and 1,876,478,048-byte safetensors file. It is the native Transformers variant of a different general-purpose image-text model, not a download mirror of earlier denied SmolVLM/Donut resources. Transfer from the official publisher is active but slow; no complete checkpoint digest, load or inference is claimed. Model card indicates MIT project with a Qwen-licensed component. No model weights are republished. The reproducible optional acquisition recipe is `scripts/fetch_internvl.py`; `scripts/internvl_benchmark.py` contains the paired general-model benchmark design matching the Paddle full-page pilot and the real Treasury oracle-token task. These adapters have been syntax-checked; actual InternVL inference awaits the official transfer.

Current durable snapshots: the whole-page Paddle pilot has 6/12 measured conditions (two layout families, not an overall score), and the real-financial oracle crop run has 142/200 measured paired outcomes, explicitly marked partial. Both long CPU benchmark scripts support safe resume with strict configuration identity. The final report will separate completed comparisons from ongoing model runs.
