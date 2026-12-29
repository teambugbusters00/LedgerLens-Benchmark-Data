"""Known-region synthetic PaddleOCR-VL diagnostic (not full-page extraction)."""
import argparse
import json
from pathlib import Path
import time
from visual_benchmark import bank_cases, transformed, extract_ocr, record
from paddle_vlm_benchmark import LocalPaddleVL, WEIGHT_SHA, check_local_model

REGIONS={
    "right_header":(640,200,1190,340),
    "footer_box":(64,1200,1170,1315),
    "side_summary":(838,352,1188,700),
    "split_columns":(460,365,1190,460)
}
CONDITIONS=("clean","blur","lowres_jpeg")


def crop(case,condition):
    image=transformed(case["image"],condition)
    box=REGIONS[case["layout"]]
    scaled=tuple(round(v*(image.width/1240 if j%2==0 else image.height/1550))
                 for j,v in enumerate(box))
    return image.crop(scaled)


def run(root,font_dir,stream=False):
    check_local_model(root)
    t=time.monotonic()
    model=LocalPaddleVL(root,"bfloat16",2)
    info={"model":"PaddleOCR-VL-1.8-0.9B",
          "scope":"oracle crop recognition diagnostic, known generated field region; not full-page localization",
          "load_seconds":round(time.monotonic()-t,3),"torch":model.torch.__version__,
          "transformers":model.transformers.__version__,"model_sha256":WEIGHT_SHA,
          "max_new_tokens":64,"conditions":CONDITIONS}
    if stream:
        print(json.dumps({"meta":info}),flush=True)
    records=[]
    for case in bank_cases(font_dir):
        if not case["id"].endswith("-00"):
            continue
        for condition in CONDITIONS:
            image=crop(case,condition)
            start=time.monotonic()
            try:
                text,n,cap=model.recognize(image,64)
                pred=extract_ocr(text,"bank");error=False
            except Exception as e:
                if stream:
                    print(json.dumps({"error_kind":type(e).__name__}),flush=True)
                pred=None;n=0;cap=False;error=True
            out=record(case,condition,"paddlevl_oracle_crop",pred,error,time.monotonic()-start)
            out.pop("_prediction")
            out.update({"generated_tokens":n,"generation_cap_reached":cap})
            records.append(out)
            if stream:
                print(json.dumps({"records":[out]}),flush=True)
    summary=[]
    for condition in sorted(CONDITIONS):
        rr=[r for r in records if r["condition"]==condition]
        n=len(rr)
        summary.append({"condition":condition,"n":n,"correct":sum(r["correct"] for r in rr),
                        "wrong":sum(r["emitted"] and not r["correct"] for r in rr),
                        "abstained":sum(not r["emitted"] for r in rr),
                        "errors":sum(r["error"] for r in rr),
                        "mean_seconds":sum(r["seconds"] for r in rr)/n})
    return {**info,"status":"completed_with_errors" if any(r["error"] for r in records) else "completed",
            "planned_image_conditions":12,"completed_image_conditions":len(records),
            "summary":summary,"records":records}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--font-dir",type=Path,default=Path("/usr/share/fonts/truetype/dejavu"))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=run(a.root,a.font_dir,True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
