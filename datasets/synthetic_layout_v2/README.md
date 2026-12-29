# Controlled synthetic statement layouts

A fixed generator in `scripts/visual_benchmark.py` creates 48 fictional statements (12 each of 4 layout families) from seed 20261230 with exact integer-cent values. These are independent of the original five Bankstatemently example files, do not contain actual borrower information, and are never counted as real imagery. All OCR model results use the same 48 fixture set and three controlled image conditions. PaddleOCR-VL's full-page pilot selects exactly the first document from each layout across three conditions (12 cases). A separate diagnostic supplies known generated field-region bounds; this is oracle localization.

The complete datasets are deterministic code-generated inputs rather than duplicated large bitmap files. Reproduction and font SHA256 digests are in `results/visual_bank_ocr.json` and the [research report](../../docs/v2-research.md).
