"""Optional acquisition of the independently published OpenGVLab general VLM.

Only run when the execution environment explicitly permits this publisher's
official ModelScope service and local storage. No fallback mirror, API key or
external document upload. The native Transformers variant needs no remote code.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE="https://www.modelscope.cn/models/OpenGVLab/InternVL3-1B-hf"
MODEL="OpenGVLab/InternVL3-1B-hf"
REVISION="567862f4e02d0229cbc04febd35f78b6a4cd97c9"
EXPECTED_WEIGHT_BYTES=1876478048


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    from modelscope.hub.snapshot_download import snapshot_download
    base=a.root.resolve();base.mkdir(parents=True,exist_ok=True)
    local=Path(snapshot_download(MODEL,revision=REVISION,local_dir=str(base/"snapshot"),
                                 cache_dir=str(base/"cache"),max_workers=2,
                                 allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","README.md"]))
    files={p.name:{"bytes":p.stat().st_size,"sha256":sha(p)}
           for p in sorted(local.iterdir()) if p.is_file()}
    if files.get("model.safetensors",{}).get("bytes")!=EXPECTED_WEIGHT_BYTES:
        raise ValueError("Publisher weight byte count mismatch")
    manifest={"source":SOURCE,"revision":REVISION,"files":files}
    (base/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(local)


if __name__=="__main__":
    main()
