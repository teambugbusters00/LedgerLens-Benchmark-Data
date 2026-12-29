"""Fetch exact pinned additional data archives, verify their SHA256 before keeping them."""
import argparse,hashlib,urllib.request
from pathlib import Path

SOURCES={'cord':('https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/7f0115a4b758a71d6473b8d085751692da2fef98/data/test-00000-of-00001-9c204eb3f4e11791.parquet','cord/test.parquet','51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7'), 'sec':('https://www.sec.gov/files/dera/data/financial-statement-data-sets/2026q3.zip','sec/2026q3.zip','b6ebdc56b78526a6423f5b99f6e355afcb0510e7264324300ee5f0d3bd1bad21')}

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=SOURCES,required=True);p.add_argument('--root',type=Path,default=Path('data/raw'));a=p.parse_args();url,path,expected=SOURCES[a.dataset];dest=a.root/path;dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(dest.suffix+'.partial')
    h=hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'LedgerLens reproducible research (public dataset)'  }),timeout=120) as src,tmp.open('wb') as out:
        while chunk:=src.read(1024*1024):h.update(chunk);out.write(chunk)
    if h.hexdigest()!=expected:tmp.unlink();raise ValueError('Source digest mismatch')
    tmp.replace(dest);print(dest)

if __name__=='__main__':main()
