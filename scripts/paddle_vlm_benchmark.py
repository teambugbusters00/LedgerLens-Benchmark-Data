"""PaddleOCR-VL 1.8 local element recognition benchmark on authorized BOS weights.

The official publisher checkpoint is acquired separately; no online inference or
model download is attempted. Full-page images are supplied as a single region,
an intentionally limited evaluation compared with the full PaddleOCR pipeline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from visual_benchmark import (
    ROOT, SEED, CONDITIONS, MODEL_PROMPTS, bank_cases, cord_cases, transformed,
    extract_ocr, record, sha, summarize, PIL_VERSION,
)

os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
SOURCE = "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/PaddleOCR-VL-1.8_infer.tar"
ARCHIVE_SHA = "d005ad7aa332788b8d0b8ca9bba3a65d026f0a201abb8caf95f6a3dd2abea7b3"
WEIGHT_SHA = "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61"


def check_local_model(path):
    files={str(p.relative_to(path)):sha(p) for p in sorted(path.rglob("*"))
           if p.is_file() and p.suffix in (".json",".safetensors",".model",".jinja")}
    if files.get("model.safetensors")!=WEIGHT_SHA:
        raise ValueError("Expected official PaddleOCR-VL-1.8 safetensors SHA256 did not match")
    if "config.json" not in files or "tokenizer.json" not in files:
        raise ValueError("Incomplete local checkpoint")
    return files


class LocalPaddleVL:
    def __init__(self,path,dtype="bfloat16",threads=4):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText,AutoProcessor
        self.torch=torch
        self.transformers=transformers
        self.dtype=dtype
        torch.set_num_threads(threads)
        torch.manual_seed(47)
        self.processor=AutoProcessor.from_pretrained(
            path,trust_remote_code=False,local_files_only=True)
        self.model=AutoModelForImageTextToText.from_pretrained(
            path,dtype=getattr(torch,dtype),device_map={"":"cpu"},
            low_cpu_mem_usage=True,use_safetensors=True,trust_remote_code=False,
            local_files_only=True).eval()

    def recognize(self,image,max_new_tokens=512):
        mess=[{"role":"user","content":[{"type":"image","image":image},
                                         {"type":"text","text":"OCR:"}]}]
        size=self.processor.image_processor.size
        inputs=self.processor.apply_chat_template(
            mess,add_generation_prompt=True,tokenize=True,return_dict=True,
            return_tensors="pt",processor_kwargs={"images_kwargs":{"size":{
                "shortest_edge":size["shortest_edge"],"longest_edge":1280*28*28}}})
        with self.torch.inference_mode():
            out=self.model.generate(**inputs,max_new_tokens=max_new_tokens,
                                    do_sample=False,use_cache=True)
        ids=out[0,inputs["input_ids"].shape[-1]:].tolist()
        decoded=self.processor.tokenizer.decode(ids,skip_special_tokens=True)
        return decoded,len(ids),len(ids)>=max_new_tokens


def run(root,dataset,font_dir,cord,conditions=CONDITIONS,per_layout=None,max_new_tokens=512,
        dtype="bfloat16",threads=4,stream=False,output=None,resume=False):
    checkpoint=check_local_model(root)
    t=time.monotonic()
    model=LocalPaddleVL(root,dtype,threads)
    load_seconds=round(time.monotonic()-t,3)
    info={"model":"PaddleOCR-VL-1.8-0.9B","source":SOURCE,
          "archive_sha256":ARCHIVE_SHA,"checkpoint_sha256":checkpoint,
          "device":"cpu","dtype":dtype,"threads":threads,
          "torch":model.torch.__version__,"transformers":model.transformers.__version__,
          "Pillow":PIL_VERSION,"load_seconds":load_seconds,
          "dataset":dataset,"seed":SEED,"conditions":conditions,
          "per_layout":per_layout,"max_new_tokens":max_new_tokens,
          "font_sha256":{n:sha(font_dir/n) for n in ("DejaVuSans.ttf","DejaVuSans-Bold.ttf")}
                        if dataset=="bank" else None,
          "scope":"Single-region OCR prompt with full-page images; not the complete PaddleOCR layout pipeline.",
          "note":"Synthetic controlled statement fixtures" if dataset=="bank" else "Official real CORD test"}
    if stream:
        print(json.dumps({"meta":info}),flush=True)
    records=[]
    if resume and output is not None and output.exists():
        previous=json.loads(output.read_text())
        keys=("model","archive_sha256","checkpoint_sha256","device","dtype","threads","torch","transformers","dataset","seed","conditions","per_layout","max_new_tokens","font_sha256")
        if any(json.dumps(previous.get(k),sort_keys=True)!=json.dumps(info.get(k),sort_keys=True) for k in keys):
            raise ValueError("Resume configuration mismatch")
        records=previous["records"]
    seen={(r["id"],r["condition"]) for r in records}
    if len(seen)!=len(records):
        raise ValueError("Duplicate prior outcomes")
    planned=4*(per_layout or 12)*len(conditions) if dataset=="bank" else None
    def save(status,elapsed):
        result={**info,"status":status,"planned_image_conditions":planned,
                "completed_image_conditions":len(records),"elapsed_seconds_this_run":elapsed,
                "summary":summarize(records),"records":records}
        if output is not None:
            output.parent.mkdir(parents=True,exist_ok=True)
            temp=output.with_suffix(output.suffix+".partial")
            temp.write_text(json.dumps(result,indent=2)+"\n")
            temp.replace(output)
        return result
    expected=set()
    start=time.monotonic()
    cases=bank_cases(font_dir) if dataset=="bank" else cord_cases(cord)
    for case in cases:
        if dataset=="bank" and per_layout is not None and int(case["id"].rsplit("-",1)[1])>=per_layout:
            continue
        for condition in conditions:
            key=(case["id"],condition)
            expected.add(key)
            if key in seen:
                continue
            begin=time.monotonic();n_tokens=0;truncated=False
            try:
                text,n_tokens,truncated=model.recognize(transformed(case["image"],condition),max_new_tokens)
                pred=extract_ocr(text,case["dataset"])
                error=False
            except Exception as e:
                if stream:
                    print(json.dumps({"error_kind":type(e).__name__,"id":case["id"],"condition":condition}),flush=True)
                pred,error=None,True
            row=record(case,condition,"paddlevl_ocr",pred,error,time.monotonic()-begin)
            row.pop("_prediction")
            row.update({"generated_tokens":n_tokens,"generation_cap_reached":truncated})
            records.append(row)
            seen.add(key)
            save("partial_running",round(time.monotonic()-start,2))
            if stream:
                print(json.dumps({"records":[row]}),flush=True)
    duration=round(time.monotonic()-start,2)
    if stream:
        print(json.dumps({"elapsed_seconds":duration}),flush=True)
    if seen!=expected or (planned is not None and len(records)!=planned):
        return save("incomplete",duration)
    return save("completed_with_errors" if any(r["error"] for r in records) else "completed",duration)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dataset",choices=("bank","cord"),required=True)
    p.add_argument("--font-dir",type=Path,default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--cord",type=Path,default=ROOT/"data/raw/cord/test.parquet")
    p.add_argument("--conditions",nargs="+",choices=CONDITIONS,default=list(CONDITIONS))
    p.add_argument("--per-layout",type=int,choices=range(1,13))
    p.add_argument("--max-new-tokens",type=int,default=512)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--dtype",choices=("bfloat16","float32"),default="bfloat16")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.output.exists() and not a.resume:
        p.error("Output exists; choose a new path or use --resume.")
    run(a.root,a.dataset,a.font_dir,a.cord,a.conditions,a.per_layout,
        a.max_new_tokens,a.dtype,a.threads,True,a.output,a.resume)


if __name__=="__main__":
    main()
