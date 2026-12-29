"""Local-only VLM benchmark runner. Real inference requires pre-acquired weights.

The task definitions and image transformations are shared with the OCR runner.
No remote code, inference endpoints, telemetry, download or user data upload.
The completed output contains outcome flags, not OCR/model text or source scans.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

from visual_benchmark import (
    ROOT, CONDITIONS, MODEL_PROMPTS, CORD_SHA, SEED, amount, bank_cases,
    cord_cases, record, sha, summarize, transformed, PIL_VERSION,
)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODELS = {
    "smol256": {
        "repo": "HuggingFaceTB/SmolVLM-256M-Instruct",
        "revision": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        "license": "Apache-2.0", "family": "general"
    },
    "smol2b": {
        "repo": "HuggingFaceTB/SmolVLM-Instruct",
        "revision": "bb436dc36521da6d8cf80a8fdeb12e6b2e323f81",
        "license": "Apache-2.0", "family": "general"
    },
    "donut": {
        "repo": "naver-clova-ix/donut-base-finetuned-cord-v2",
        "revision": "8003d433113256b4ce3a0f5bf604b29ff78a7451",
        "license": "MIT", "family": "specialized_cord"
    }
}


def snapshot_manifest(path, model):
    path = Path(path).absolute()
    if path.name != MODELS[model]["revision"]:
        raise ValueError("Provide the local Hugging Face snapshot directory named by the pinned commit.")
    if not (path/"config.json").is_file():
        raise FileNotFoundError("Pinned local checkpoint config is absent.")
    files = {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*"))
             if p.is_file() and p.suffix in (".json", ".model", ".safetensors", ".bin", ".txt")}
    weights = [name for name in files if name.endswith((".safetensors", ".bin"))]
    if not weights:
        raise FileNotFoundError("No local PyTorch checkpoint weights were found.")
    if model.startswith("smol") and not any(name.endswith(".safetensors") for name in weights):
        raise ValueError("SmolVLM must use safetensors weights.")
    return files


def donut_total(decoded):
    values = re.findall(r"<s_total_price>(.*?)</s_total_price>", decoded, flags=re.S)
    if len(values) != 1:
        return None
    return amount(values[0], "cord")


def check_model_task(model, dataset):
    if model == "donut" and dataset != "cord":
        raise ValueError("Donut CORD checkpoint is in-domain specialized; not a bank QA model.")


class LocalModel:
    def __init__(self, name, path, device, dtype):
        import torch
        import transformers
        from transformers import AutoProcessor, AutoModelForVision2Seq
        from transformers import DonutProcessor, VisionEncoderDecoderModel

        self.name = name
        self.torch = torch
        self.transformers = transformers
        self.device = device
        self.dtype = getattr(torch, dtype)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but unavailable.")
        torch.manual_seed(47)
        torch.set_num_threads(4)
        opts = dict(local_files_only=True, trust_remote_code=False)
        if name == "donut":
            # The official pinned Donut release contains a PyTorch .bin.
            # Require restricted weights-only loading on supported PyTorch;
            # do not load arbitrary pickle files or custom remote code.
            major_minor = tuple(int(s) for s in torch.__version__.split("+")[0].split(".")[:2])
            if major_minor < (2, 6):
                raise RuntimeError("Donut requires PyTorch >=2.6 for restricted weight loading.")
            self.processor = DonutProcessor.from_pretrained(path, **opts)
            self.model = VisionEncoderDecoderModel.from_pretrained(
                path, torch_dtype=self.dtype, weights_only=True, **opts)
        else:
            self.processor = AutoProcessor.from_pretrained(path, **opts)
            self.model = AutoModelForVision2Seq.from_pretrained(
                path, use_safetensors=True, torch_dtype=self.dtype, **opts)
        self.model.to(device).eval()

    def move(self, values):
        return {k: v.to(device=self.device, dtype=self.dtype) if v.is_floating_point()
                else v.to(self.device) for k, v in values.items()}

    def predict(self, image, dataset):
        check_model_task(self.name, dataset)
        with self.torch.inference_mode():
            if self.name == "donut":
                tokenizer = self.processor.tokenizer
                inputs = self.processor(image, return_tensors="pt")
                pixels = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
                prompt = tokenizer("<s_cord-v2>", add_special_tokens=False,
                                   return_tensors="pt").input_ids.to(self.device)
                ids = self.model.generate(
                    pixel_values=pixels, decoder_input_ids=prompt,
                    max_length=min(768, self.model.decoder.config.max_position_embeddings),
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                    bad_words_ids=[[tokenizer.unk_token_id]], num_beams=1, do_sample=False)
                return donut_total(tokenizer.decode(ids[0], skip_special_tokens=False))
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": MODEL_PROMPTS[dataset]}]}]
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.move(self.processor(text=prompt, images=[image], return_tensors="pt"))
            ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=24)
            tail = ids[:, inputs["input_ids"].shape[-1]:]
            return amount(self.processor.batch_decode(tail, skip_special_tokens=True)[0], dataset)


def fingerprint(info):
    return hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".partial")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--dataset", choices=("cord", "bank"), required=True)
    p.add_argument("--cord", type=Path, default=ROOT/"data/raw/cord/test.parquet")
    p.add_argument("--font-dir", type=Path, default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    check_model_task(a.model, a.dataset)
    if a.output.exists() and not a.resume:
        p.error("Output already exists; choose a new path or use --resume.")
    manifest = snapshot_manifest(a.snapshot, a.model)
    if a.dataset == "cord" and sha(a.cord) != CORD_SHA:
        raise ValueError("CORD archive mismatch.")
    model = LocalModel(a.model, a.snapshot, a.device, a.dtype)
    info = {
        "model": MODELS[a.model], "checkpoint_sha256": manifest,
        "torch": model.torch.__version__, "transformers": model.transformers.__version__,
        "device": a.device, "dtype": a.dtype, "conditions": CONDITIONS,
        "dataset": a.dataset, "seed": SEED, "Pillow": PIL_VERSION,
        "cord_sha256": CORD_SHA if a.dataset == "cord" else None,
        "fonts": {n:sha(a.font_dir/n) for n in ("DejaVuSans.ttf","DejaVuSans-Bold.ttf")}
                 if a.dataset == "bank" else None,
        "prompt": "<s_cord-v2>" if a.model == "donut" else MODEL_PROMPTS[a.dataset],
        "max_tokens": 768 if a.model == "donut" else 24,
        "scope": "in-domain, trained for CORD layout; pretraining overlaps not excluded"
                 if a.model == "donut" else "general model; training overlap not excluded"
    }
    fp = fingerprint(info)
    result = {"config": info, "fingerprint": fp, "status": "in_progress", "records": []}
    if a.resume and a.output.exists():
        old = json.loads(a.output.read_text())
        if old["fingerprint"] != fp:
            raise ValueError("Resume configuration or checkpoint mismatch.")
        result["records"] = old["records"]
    seen = {(r["id"], r["condition"]) for r in result["records"]}
    if len(seen) != len(result["records"]):
        raise ValueError("Duplicate prior records")
    cases = bank_cases(a.font_dir) if a.dataset == "bank" else cord_cases(a.cord)
    for case in cases:
        for condition in CONDITIONS:
            key = (case["id"], condition)
            if key in seen:
                continue
            start = time.monotonic()
            try:
                pred = model.predict(transformed(case["image"], condition), case["dataset"])
                error = False
            except Exception as e:
                # No model text or document contents in exception logs.
                print(f"{case['id']} {condition}: {type(e).__name__}", flush=True)
                pred, error = None, True
            row = record(case, condition, a.model, pred, error, time.monotonic()-start)
            row.pop("_prediction")
            result["records"].append(row)
            seen.add(key)
            result["summary"] = summarize(result["records"])
            atomic_json(a.output, result)
            print(f"measured {len(seen)} image conditions", flush=True)
    result["status"] = ("completed_with_errors" if any(r["error"] for r in result["records"])
                        else "completed")
    result["summary"] = summarize(result["records"])
    atomic_json(a.output, result)


if __name__ == "__main__":
    main()
