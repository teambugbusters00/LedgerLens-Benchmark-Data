# Model provenance (local checkpoints, no model weights mirrored)

| Model | Source | Role / state |
|---|---|---|
| RapidOCR 3.9.2 publisher wheel, PP-OCRv6 small detection and recognition, orientation classifier | [Official package](https://pypi.org/project/rapidocr/3.9.2/) and [RapidOCR project](https://github.com/RapidAI/RapidOCR) | Actual neural OCR inference measured. Checkpoint SHA256 + runtime versions in results. |
| PaddleOCR-VL-1.8-0.9B | [Official PaddlePaddle release documentation](https://github.com/paddlepaddle/paddleocr/blob/main/docs/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL-1.8.en.md); [original BOS archive](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PaddleOCR-VL-1.8_infer.tar) | Actual VLM loaded and inferred locally via CPU Transformers, archive and safetensors checksums in `results/paddlevl_acquisition.json`. Bundled license Apache-2.0. |
| InternVL3-1B-hf | [Official OpenGVLab ModelScope repository](https://www.modelscope.cn/models/OpenGVLab/InternVL3-1B-hf), pinned revision `567862f4e02d0229cbc04febd35f78b6a4cd97c9` | General-purpose visual QA model; transfer paused at 46,098,696 / 1,876,478,048 bytes due to slow throughput; no inference or complete weight digest yet. Model card: MIT project, Qwen component license. |
| SmolVLM 256M and 2.2B; Donut CORD | Details in [V2 research report](../docs/v2-research.md) | Planned comparison; no claim that earlier blocked checkpoint transfers or model inference completed. |

The repository stores executable local-only inference and benchmarking code, checkpoint source identities and actual measured results. It does not redistribute multi-gigabyte model binaries, use paid inference APIs, or transfer user financial documents to an external model service. Follow each publisher's license and the execution environment's access policy when acquiring weights. No alternate mirror of a denied checkpoint is used.
