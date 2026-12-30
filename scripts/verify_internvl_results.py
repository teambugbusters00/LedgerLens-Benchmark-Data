"""Validate published InternVL Treasury evidence, without downloading weights."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/"results"
read=lambda name:json.loads((root/name).read_text())
r=read("internvl_treasury.json")
f=read("internvl_treasury_fixtures.json")
m=read("internvl_treasury_checkpoint.json")
p=read("treasury_vlm_crop.json")
key=lambda x:(x["id"],x["doc"],x["page"],x["condition"])
assert r["status"]=="completed" and r["completed_records"]==100 and r["planned_records"]==100
rows=r["records"];keys={key(x) for x in rows};assert len(rows)==len(keys)==100
assert f["real_case_identity_match"] and keys=={key(x) for x in f["real_cases"]}
assert f["treasury_sources"]==p["sources"]
assert all(keys=={key(x) for x in p["records"] if x["method"]==method} for method in ("paddlevl_crop","tesseract_crop"))
assert r["checkpoint"]==m["files"] and m["files"]["model.safetensors"]["bytes"]==1876478048
assert m["files"]["model.safetensors"]["sha256"]=="fdf8d51c7db5e31938300642b1bebce7f28592a2adefafc931cb8c21a8395517"
assert all(not x["error"] and not x["generation_cap_reached"] for x in rows)
for s in r["summary"]:
    group=[x for x in rows if x["condition"]==s["condition"]]
    correct=sum(x["correct"] for x in group)
    wrong=sum(x["emitted"] and not x["correct"] and not x["error"] for x in group)
    abstain=sum(not x["emitted"] and not x["error"] for x in group)
    assert len(group)==s["n"]==50 and (correct,wrong,abstain)==(s["correct"],s["wrong"],s["abstained"])
    assert correct+wrong+abstain==50
    print(s["condition"],correct,"correct",wrong,"wrong",abstain,"abstained")
assert not f["matches_prior_fixture_fonts"]
print("PASS: 100 actual generation records, identities, exact checkpoint, aggregate counts, font skip.")
