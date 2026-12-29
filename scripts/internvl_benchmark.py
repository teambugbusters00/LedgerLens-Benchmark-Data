"""Independent general-purpose InternVL3-1B-hf local VLM comparisons.

The official OpenGVLab ModelScope snapshot is pinned; no model downloads or
external inference occur here. Matches the Paddle VLM bank pilot and the real
Treasury oracle crop test. Prompt-only visual QA; no model fine-tuning.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

from visual_benchmark import (
    CONDITIONS, bank_cases, transformed, amount, record, sha, summarize,
    MODEL_PROMPTS,
)
from treasury_vlm_crop import selected_cases, crop, unique_number, CONDITIONS as REAL_CONDITIONS

os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"

SOURCE = "https://www.modelscope.cn/models/OpenGVLab/InternVL3-1B-hf"
REVISION = "567862f4e02d0229cbc04febd35f78b6a4cd97c9"
WEIGHT_BYTES = 1876478048
TOKEN_PROMPT = "Read the single printed number in this image. Return only its exact numeric text, including any sign, decimal point or comma, or UNKNOWN if unclear."


def verify_snapshot(root, manifest_path):
    d=json.loads(manifest_path.read_text())
    if d["source"]!=SOURCE or d["revision"]!=REVISION:
        raise ValueError("Checkpoint identity mismatch")
    files=d["files"]
    if files.get("model.safetensors",{}).get("bytes")!=WEIGHT_BYTES:
        raise ValueError("Checkpoint byte count mismatch")
    for name,spec in files.items():
        path=root/name
        if path.parent!=root or not path.is_file():
            raise ValueError("Missing or unexpected snapshot file")
        if path.stat().st_size!=spec["bytes"] or sha(path)!=spec["sha256"]:
            raise ValueError("Snapshot checksum mismatch")
    return d


class LocalInternVL:
    def __init__(self,root,threads=3):
        import torch,transformers
        from transformers import AutoProcessor,AutoModelForImageTextToText
        self.torch=torch;self.transformers=transformers
        torch.set_num_threads(threads);torch.manual_seed(47)
        self.processor=AutoProcessor.from_pretrained(root,trust_remote_code=False,local_files_only=True)
        self.model=AutoModelForImageTextToText.from_pretrained(
            root,device_map={"":"cpu"},dtype=torch.bfloat16,low_cpu_mem_usage=True,
            trust_remote_code=False,local_files_only=True,use_safetensors=True).eval()

    def answer(self,image,prompt):
        messages=[{"role":"user","content":[{"type":"image","image":image},
                                             {"type":"text","text":prompt}]}]
        batch=self.processor.apply_chat_template(
            messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors="pt")
        batch={k:(v.to(dtype=self.torch.bfloat16) if v.is_floating_point() else v)
               for k,v in batch.items()}
        with self.torch.inference_mode():
            out=self.model.generate(**batch,do_sample=False,max_new_tokens=24,use_cache=True)
        ids=out[0,batch["input_ids"].shape[-1]:]
        return self.processor.decode(ids,skip_special_tokens=True),len(ids)


def real_summary(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["condition"]].append(r)
    out=[]
    for condition,rr in sorted(groups.items()):
        n=len(rr);c=sum(r["correct"] for r in rr);e=sum(r["emitted"] for r in rr)
        out.append({"condition":condition,"n":n,"correct":c,"wrong":e-c,
                    "abstained":n-e,"errors":sum(r["error"] for r in rr),
                    "accuracy":c/n,"precision":c/e if e else None,
                    "mean_seconds":sum(r["seconds"] for r in rr)/n})
    return out


def run(root,manifest_path,dataset,output=None,resume=False,font_dir=None,treasury=None,threads=3,stream=True):
    ident=verify_snapshot(root,manifest_path)
    start=time.monotonic();model=LocalInternVL(root,threads)
    info={"model":"OpenGVLab/InternVL3-1B-hf","source":SOURCE,"revision":REVISION,
          "checkpoint":ident["files"],"torch":model.torch.__version__,
          "transformers":model.transformers.__version__,"device":"cpu","dtype":"bfloat16",
          "threads":threads,"max_new_tokens":24,"load_seconds":round(time.monotonic()-start,3),
          "dataset":dataset,"prompt":MODEL_PROMPTS["bank"] if dataset=="bank" else TOKEN_PROMPT,
          "scope":"Whole-page exact closing balance on 4 synthetic layouts, same pilot as Paddle"
                  if dataset=="bank" else "Real Treasury native numeric-word oracle crop; not field localization."}
    cases=list(c for c in bank_cases(font_dir) if c["id"].endswith("-00")) if dataset=="bank" else list(selected_cases(treasury))
    conditions=CONDITIONS if dataset=="bank" else REAL_CONDITIONS
    info["conditions"]=conditions
    expected={(c["id"],cond) for c in cases for cond in conditions}
    records=[]
    if resume and output is not None and output.exists():
        previous=json.loads(output.read_text())
        for k in ("source","revision","checkpoint","torch","transformers","dataset","conditions","prompt","max_new_tokens","dtype","threads"):
            if json.dumps(info[k],sort_keys=True)!=json.dumps(previous[k],sort_keys=True):
                raise ValueError("Resume configuration mismatch")
        records=previous["records"]
    seen={(r["id"],r["condition"]) for r in records}
    if len(seen)!=len(records) or seen-expected:
        raise ValueError("Invalid or duplicated resume records")
    if stream:
        print(json.dumps({"meta":info,"planned_records":len(expected)}),flush=True)
    start=time.monotonic()
    def save(status):
        result={**info,"status":status,"planned_records":len(expected),"completed_records":len(records),
                "elapsed_seconds_this_run":round(time.monotonic()-start,2),
                "summary":summarize(records) if dataset=="bank" else real_summary(records),
                "records":records}
        if output is not None:
            output.parent.mkdir(parents=True,exist_ok=True);tmp=output.with_suffix(output.suffix+".partial")
            tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(output)
        return result
    for case in cases:
        for condition in conditions:
            key=(case["id"],condition)
            if key in seen:continue
            image=transformed(case["image"],condition) if dataset=="bank" else crop(case,condition)
            begin=time.monotonic();n=0
            try:
                text,n=model.answer(image,info["prompt"])
                pred=amount(text,"bank") if dataset=="bank" else unique_number(text)
                error=False
            except Exception as e:
                if stream:print(json.dumps({"error_kind":type(e).__name__}),flush=True)
                pred=None;error=True
            if dataset=="bank":
                row=record(case,condition,"internvl3_qa",pred,error,time.monotonic()-begin)
                row.pop("_prediction")
            else:
                row={"id":case["id"],"doc":case["doc"],"page":case["page"],"condition":condition,
                     "method":"internvl3_crop","correct":pred is not None and pred==case["gold"],
                     "emitted":pred is not None,"error":error,"seconds":round(time.monotonic()-begin,4)}
            row.update({"generated_tokens":n,"generation_cap_reached":n>=24})
            records.append(row);seen.add(key);save("partial_running")
            if stream:print(json.dumps({"records":[row]}),flush=True)
    return save("completed_with_errors" if any(r["error"] for r in records) else "completed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--dataset",choices=("bank","treasury"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--font-dir",type=Path,default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--treasury",type=Path)
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    if a.output.exists() and not a.resume:p.error("Output exists; choose a new path or use --resume.")
    if a.dataset=="treasury" and a.treasury is None:p.error("--treasury is required for the real dataset")
    run(a.root,a.manifest,a.dataset,a.output,a.resume,a.font_dir,a.treasury,a.threads)


if __name__=="__main__":
    main()
