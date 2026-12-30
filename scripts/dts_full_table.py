"""Full-page public Treasury Table II extraction, independent official API row/field gold.
No native PDF text or reference row values in raster OCR prediction. Layout prior frozen from a single dev report.
"""
import argparse, collections, concurrent.futures, csv, hashlib, io, json, math, os, re, subprocess, time
from difflib import SequenceMatcher
import threading
import importlib.metadata
import numpy as np
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from PIL import Image,ImageFilter
import fitz

API="https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/deposits_withdrawals_operating_cash"
PDF_BASE="https://fiscaldata.treasury.gov/static-data/published-reports/dts/DailyTreasuryStatement_"
DEV="2025-05-29"
TEST=("2024-02-15","2024-08-15","2024-11-15","2025-01-15","2025-04-15","2025-08-15","2025-11-14","2026-01-15","2026-04-15","2026-08-14","2026-11-16","2026-12-02")
FIELDS=("transaction_today_amt","transaction_mtd_amt","transaction_fytd_amt")
CONDITIONS={"clean":(240,False),"moderate":(150,True),"severe":(75,True)}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(url,p):
    if p.exists():return
    for attempt in range(2):
        try:
            with urlopen(Request(url,headers={"User-Agent":"LedgerLens-public-financial-research/1.0"}),timeout=35) as r:data=r.read()
            if not data:raise ValueError("empty source")
            p.write_bytes(data);return
        except Exception as e:last=e
    raise last
def acquire(date,root):
    folder=root/date;folder.mkdir(parents=True,exist_ok=True)
    query=API+"?"+urlencode({"filter":"record_date:eq:"+date,"page[size]":500,"sort":"src_line_nbr"})
    pdf_url=PDF_BASE+date.replace("-","")+".pdf";pdf=folder/"report.pdf";gold=folder/"gold.json"
    fetch(query,gold);fetch(pdf_url,pdf)
    j=json.loads(gold.read_text());data=j["data"];assert data and all(r["record_date"]==date for r in data)
    assert int(j["meta"]["total-count"])==len(data),"truncated API response"
    with fitz.open(pdf) as d:pages=len(d)
    rows=[]
    for x in data:
        if x["account_type"]=="Treasury General Account (TGA)" and x["transaction_type"] in ("Deposits","Withdrawals"):
            assert all(re.fullmatch(r"-?\d+",x[k]) for k in FIELDS)
            rows.append({"side":x["transaction_type"],"label":x["transaction_catg"],"values":[int(x[k]) for k in FIELDS],"line":x["src_line_nbr"]})
    assert rows
    return pdf,rows,{"date":date,"pdf_url":pdf_url,"api_url":query,"pdf_sha256":digest(pdf),"api_sha256":digest(gold),"pages":pages,"target_rows":len(rows)}
def norm(s):
    return re.sub(r"[^a-z0-9]","",s.lower().replace("&","and").replace("’","'"))
def parse_int(s):
    s=s.strip().replace("−","-").replace("$","").replace(",","").replace(" ","")
    if re.fullmatch(r"\(\d+\)",s):s="-"+s[1:-1]
    return int(s) if re.fullmatch(r"-?\d+",s) else None
def xyword(x0,y0,x1,y1,text,w,h):
    return (x0*609.448/w,y0*792/h,x1*609.448/w,y1*792/h,text)
def native(page):return [xyword(*w[:5],page.rect.width,page.rect.height) for w in page.get_text("words")]
def raster(page,condition):
    dpi,compressed=CONDITIONS[condition];pix=page.get_pixmap(dpi=dpi,alpha=False);im=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
    if compressed:
        im=im.filter(ImageFilter.GaussianBlur(0.35 if condition=="moderate" else .6))
        out=io.BytesIO();im.save(out,format="JPEG",quality=70 if condition=="moderate" else 35);out.seek(0);im=Image.open(out).convert("RGB")
    return im
def ocr(page,condition):
    im=raster(page,condition);buf=io.BytesIO();im.save(buf,format="PNG")
    p=subprocess.run(["tesseract","stdin","stdout","-l","eng","--psm","11","tsv"],input=buf.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=120,env={**os.environ,"OMP_THREAD_LIMIT":"1"})
    out=[]
    for r in csv.DictReader(io.StringIO(p.stdout.decode(errors="replace")),delimiter="\t"):
        if r.get("level")!="5" or not r.get("text","").strip():continue
        x,y,w,h=(int(r[k]) for k in ("left","top","width","height"));out.append(xyword(x,y,x+w,y+h,r["text"],im.width,im.height))
    return out
RAPID_WEIGHTS={
 "ch_ppocr_mobile_v2.0_cls_mobile.onnx":"e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
 "PP-OCRv6_rec_small.onnx":"6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
 "PP-OCRv6_det_small.onnx":"090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"}
_LOCAL=threading.local()
def rapid_validate():
    import rapidocr
    base=Path(rapidocr.__file__).parent/"models"
    hashes={n:digest(base/n) for n in RAPID_WEIGHTS}
    assert hashes==RAPID_WEIGHTS, hashes
    return hashes
def rapid(page,condition):
    if not hasattr(_LOCAL,"rapid"):
        from rapidocr import RapidOCR
        _LOCAL.rapid=RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads":2,"EngineConfig.onnxruntime.inter_op_num_threads":1,"Global.log_level":"warning"})
    im=raster(page,condition)
    res=_LOCAL.rapid(np.asarray(im)[:,:,::-1].copy())
    words=[]
    if res.boxes is not None and res.txts is not None:
        for box,t in zip(res.boxes,res.txts):
            b=np.asarray(box);words.append(xyword(float(b[:,0].min()),float(b[:,1].min()),float(b[:,0].max()),float(b[:,1].max()),str(t),im.width,im.height))
    return words
def agreement(a,b):
    """Evidence agreement between independent OCR engines. No reference labels or values."""
    out=[];used=set()
    for row in a:
        cy=(row["label_bbox"][1]+row["label_bbox"][3])/2
        matches=[]
        for j,o in enumerate(b):
            if j in used or row["side"]!=o["side"] or row["page"]!=o["page"]:continue
            cy2=(o["label_bbox"][1]+o["label_bbox"][3])/2
            sim=SequenceMatcher(None,norm(row["label"]),norm(o["label"]),autojunk=False).ratio()
            if abs(cy-cy2)<=4.2 and sim>=.88:matches.append((sim,j,o))
        if len(matches)!=1:continue
        _,j,o=matches[0];used.add(j)
        vals=[v if v is not None and v==w else None for v,w in zip(row["values"],o["values"])]
        if any(v is not None for v in vals):
            out.append({**row,"values":vals,"value_bbox":[b if v is not None else None for b,v in zip(row["value_bbox"],vals)]})
    return out

def cluster(words,tol=3.3):
    bins=[]
    for w in sorted(words,key=lambda w:(w[1]+w[3])/2):
        cy=(w[1]+w[3])/2
        if bins and abs(cy-bins[-1][0])<=tol:
            b=bins[-1][1];b.append(w);bins[-1][0]=sum((x[1]+x[3])/2 for x in b)/len(b)
        else:bins.append([cy,[w]])
    return [(y,sorted(b,key=lambda w:w[0])) for y,b in bins]
def detect_segment(words):
    """Find side-by-side Deposits/Withdrawals table header. Never use gold or native on raster input."""
    for y,group in cluster(words,4):
        left=any(norm(w[4])=="deposits" and 70<=w[0]<=145 for w in group)
        right=any(norm(w[4])=="withdrawals" and 330<=w[0]<=425 for w in group)
        today=sum(norm(w[4])=="today" for w in group)
        if left and right and today>=1:
            end=775
            for y2,g in cluster(words,5):
                if y2>y+30 and any(norm(w[4])=="table" for w in g) and any(norm(w[4]).startswith("iii") for w in g):end=min(end,y2-5)
            return y+11,end
    return None
def extract_rows(words,page,method):
    section=detect_segment(words)
    if section is None:return []
    top,bottom=section;rows=[]
    for side,(a,b,labelend,ends) in {"Deposits":(30,310,180,(218.4,260.9,306.3)),"Withdrawals":(310,590,451,(489.8,532.4,577.9))}.items():
        selected=[w for w in words if a<=((w[0]+w[2])/2)<b and top<(w[1]+w[3])/2<bottom]
        for y,line in cluster(selected):
            l=[w for w in line if w[0]<labelend and not w[4] in ("$","|")]
            label=" ".join(w[4] for w in l).strip()
            if not label or not re.search("[A-Za-z]",label) or norm(label).startswith(("treasurygeneralaccount","totaldeposits","totalwithdrawals","subtotal")) or norm(label) in ("this","fiscal","todate","year","month"):
                continue
            val_words=[w for w in line if w[0]>=labelend and parse_int(w[4]) is not None]
            if not val_words:continue
            if method=="last3":
                vals=[parse_int(w[4]) for w in val_words[-3:]]
                if len(vals)<3:vals=[None]*(3-len(vals))+vals
                evidence=[None]*(3-len(val_words[-3:]))+[[round(w[i],2) for i in range(4)] for w in val_words[-3:]]
            else:
                vals=[];evidence=[]
                for end in ends:
                    matches=[w for w in val_words if abs(w[2]-end)<=12]
                    # refuse ambiguous or missing position rather than shift columns
                    if len(matches)==1:
                        vals.append(parse_int(matches[0][4]));evidence.append([round(matches[0][i],2) for i in range(4)])
                    else:vals.append(None);evidence.append(None)
            rows.append({"side":side,"label":label,"values":vals,"page":page,"label_bbox":[round(min(w[0] for w in l),2),round(min(w[1] for w in l),2),round(max(w[2] for w in l),2),round(max(w[3] for w in l),2)],"value_bbox":evidence})
    return rows
def score(gold,pred,allow_fuzzy=False):
    # Label-only, side-specific one-to-one mapping. Never match numeric values to reference.
    candidates=[]
    for i,a in enumerate(gold):
        for j,b in enumerate(pred):
            if a["side"]!=b["side"]:continue
            x,z=norm(a["label"]),norm(b["label"])
            if x==z:s=1.0
            elif allow_fuzzy and len(x)>8 and len(z)>8:s=SequenceMatcher(None,x,z,autojunk=False).ratio()
            else:continue
            if s>=.90:candidates.append((s,i,j))
    paired=[];usedg=set();usedp=set()
    for s,i,j in sorted(candidates,key=lambda x:(-x[0],x[1],x[2])):
        if i not in usedg and j not in usedp:usedg.add(i);usedp.add(j);paired.append((s,i,j))
    correct_fields=0;correct_rows=0;wrong_fields=0;abstained_fields=0;matched_fields_emitted=0;fuzzy=0
    for s,i,j in paired:
        a,b=gold[i],pred[j];fuzzy+=s<1
        good=0
        for av,bv in zip(a["values"],b["values"]):
            if bv is None:abstained_fields+=1
            else:
                matched_fields_emitted+=1;correct_fields+=av==bv;wrong_fields+=av!=bv;good+=av==bv
        correct_rows+=good==3
    emitted=sum(x is not None for b in pred for x in b["values"])
    complete_pred=sum(all(x is not None for x in b["values"]) for b in pred)
    return {"gold_rows":len(gold),"predicted_rows":len(pred),"label_matches":len(paired),"fuzzy_label_matches":fuzzy,"row_exact":correct_rows,"predicted_complete_rows":complete_pred,"reference_fields":3*len(gold),"emitted_fields":emitted,"correct_fields":correct_fields,"wrong_emitted_fields":emitted-correct_fields,"unmatched_predicted_rows":len(pred)-len(paired),"unmatched_reference_rows":len(gold)-len(paired),"matched_abstained_fields":abstained_fields,"matched_wrong_fields":wrong_fields,"document_exact":correct_rows==len(gold) and len(pred)==len(gold) and emitted==3*len(gold)}
def evaluate_date(date,root,conditions,expected=None):
    pdf,gold,spec=acquire(date,root);out=[]
    if expected:
        assert all(spec[k]==expected[k] for k in ("pdf_sha256","api_sha256","pages","target_rows")), "pinned publisher PDF/API digest or row count mismatch"
    with fitz.open(pdf) as doc:
        for condition in ("native",*conditions):
            st=time.monotonic();allwords=[];rapidwords=[];errors=0;rerrors=0
            for i,p in enumerate(doc):
                try:allwords.append((i+1,native(p) if condition=="native" else ocr(p,condition)))
                except Exception:errors+=1
                if condition!="native":
                    try:rapidwords.append((i+1,rapid(p,condition)))
                    except Exception as exc:
                        print(date,condition,i+1,"RapidOCR error",type(exc).__name__,flush=True);rerrors+=1
            predsets={}
            for name,boxes,err in ((("native" if condition=="native" else "tesseract"),allwords,errors),("rapidocr",rapidwords,rerrors)):
                if name=="rapidocr" and condition=="native":continue
                for method in ("last3","spatial"):
                    preds=[]
                    for pn,words in boxes:preds.extend(extract_rows(words,pn,method))
                    predsets[name+"_"+method]=(preds,err)
            if condition!="native":
                predsets["agreement_spatial"]=(agreement(predsets["rapidocr_spatial"][0],predsets["tesseract_spatial"][0]),errors+rerrors)
            for method,(preds,err) in predsets.items():
                if condition=="clean" and method in ("rapidocr_spatial","agreement_spatial"):
                    spec.setdefault("evidence_examples",{})[method]=preds[:10]
                for allow_fuzzy in (False,True):
                    out.append({"date":date,"condition":condition,"method":method,"label_matching":"fuzzy" if allow_fuzzy else "exact","pages":len(doc),"ocr_errors":err,"seconds":round(time.monotonic()-st,3),**score(gold,preds,allow_fuzzy)})
    return spec,out
def aggregate(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[(r["condition"],r["method"],r["label_matching"])].append(r)
    out=[]
    for (c,m,l),rr in sorted(groups.items()):
        sums={k:sum(x[k] for x in rr) for k in ("gold_rows","predicted_rows","label_matches","row_exact","predicted_complete_rows","reference_fields","emitted_fields","correct_fields","wrong_emitted_fields","unmatched_predicted_rows","unmatched_reference_rows","matched_abstained_fields","ocr_errors","document_exact")}
        safe=lambda a,b:a/b if b else None
        out.append({"condition":c,"method":m,"label_matching":l,"documents":len(rr),**sums,"field_recall":safe(sums["correct_fields"],sums["reference_fields"]),"field_precision":safe(sums["correct_fields"],sums["emitted_fields"]),"row_recall":safe(sums["row_exact"],sums["gold_rows"]),"row_precision":safe(sums["row_exact"],sums["predicted_complete_rows"]),"label_recall":safe(sums["label_matches"],sums["gold_rows"]),"field_coverage":safe(sums["emitted_fields"],sums["reference_fields"]),"document_exact_rate":safe(sums["document_exact"],len(rr))})
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--dev",action="store_true");p.add_argument("--workers",type=int,default=3);p.add_argument("--source-manifest",type=Path);p.add_argument("--conditions",nargs="*",choices=CONDITIONS,default=list(CONDITIONS));a=p.parse_args()
    weights=rapid_validate();import cv2;cv2.setNumThreads(1)
    dates=[DEV] if a.dev else list(TEST);expected={}
    if a.source_manifest:
        pinned=json.loads(a.source_manifest.read_text());assert set(pinned["requested_dates"])==set(TEST) and not pinned["failures"]
        expected={x["date"]:x for x in pinned["sources"]}
    sources=[];records=[];failures=[];start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures={ex.submit(evaluate_date,date,a.root,a.conditions,expected.get(date)):date for date in dates}
        for fut in concurrent.futures.as_completed(futures):
            date=futures[fut]
            try:
                src,rr=fut.result();sources.append(src);records.extend(rr);print(date,src["target_rows"],"rows",len(rr),"records",flush=True)
            except Exception as e:failures.append({"date":date,"error":str(e)});print(date,"FAILED",e,flush=True)
            result={"scope":"Actual public Daily Treasury Statement Table II; matching official machine-readable API reference, not retail bank accounts. Full PDF-page input, domain-specific coordinate prior calibrated on one dev statement; raster OCR never sees native words or gold data. Row label and side match independent of amounts. Strict normalized label matching primary; high-threshold fuzzy secondary. All selected test dates recorded including failures.","development_date":DEV,"requested_dates":dates,"source_manifest":sorted(sources,key=lambda s:s["date"]),"failures":failures,"elapsed_seconds":round(time.monotonic()-start,2),"conditions":CONDITIONS,"rapidocr_weight_sha256":weights,"runtime":{"rapidocr":importlib.metadata.version("rapidocr"),"onnxruntime":importlib.metadata.version("onnxruntime"),"pymupdf":fitz.VersionBind,"tesseract":subprocess.check_output(["tesseract","--version"]).decode().splitlines()[0]},"records":sorted(records,key=lambda r:(r["date"],r["condition"],r["method"],r["label_matching"])),"summary":aggregate(records)}
            a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["summary"],indent=2),flush=True)
if __name__=="__main__":main()
