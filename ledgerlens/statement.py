"""Native PDF transaction-row extraction with explicit template limitations and coordinate evidence."""
from __future__ import annotations
from dataclasses import dataclass,asdict
from decimal import Decimal,InvalidOperation
from pathlib import Path
import hashlib,json,re
import fitz

@dataclass(frozen=True)
class Evidence:
    page:int
    bbox:tuple[float,float,float,float]
    text:str

@dataclass(frozen=True)
class Transaction:
    date:str
    amount:str
    direction:str|None
    balance:str|None
    evidence:dict
    account_group:str

DATE_FULL=re.compile(r'\d{2}/\d{2}/\d{4}$')
DATE_SHORT=re.compile(r'\d{2}/\d{2}$')
DUTCH=re.compile(r'\d{2}\.\d{2}$')
MONTH_EN=re.compile(r'Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec',re.I)
MONTH_FR=re.compile(r'janv\.|févr\.|mars|avr\.|mai|juin|juill\.|août|sept\.|oct\.|nov\.|déc\.',re.I)
MONEY=re.compile(r'^[+−-]?(?:\d{1,3}(?:[ ,.]\d{3})+|\d+)[.,]\d{2}$')


def decimal_text(raw,separator):
    s=raw.replace('−','-').replace('\u00a0',' ').replace(' ','')
    if not MONEY.fullmatch(s): return None
    s=s.replace(',','') if separator=='.' else s.replace('.','').replace(',','.')
    try: return Decimal(s)
    except InvalidOperation: return None


def evidence(page,words):
    return asdict(Evidence(page,tuple(round(x,3) for x in (min(w[0] for w in words),min(w[1] for w in words),max(w[2] for w in words),max(w[3] for w in words))),' '.join(w[4] for w in words)))


def extract_column(line,lo,hi,separator):
    ws=[w for w in line if lo<=w[2]<=hi and (re.fullmatch(r'[+−-]?\d{1,3}',w[4]) or MONEY.fullmatch(w[4]))]
    if not ws:return None
    raw=' '.join(w[4] for w in ws);v=decimal_text(raw,separator)
    if v is None:return None
    return v,ws


def classify_line(line,template,page):
    words=[w[4] for w in line]; first=line[0]
    if template=='bsb-001' and first[0]<75 and DATE_FULL.fullmatch(words[0]):
        if len(words)<3:return None
        return line[:1],((295,360,'debit'),(380,445,'credit')),(470,540),'.','one'
    if template=='bsb-002' and first[0]<70 and DATE_SHORT.fullmatch(words[0]) and len(words)>1 and DATE_SHORT.fullmatch(words[1]):
        return line[:2],((440,485,None),),None,'.','one'
    if template=='bsb-003' and first[0]<65 and len(words)>2 and words[0].isdigit() and DUTCH.fullmatch(words[2]):
        return line[:2],((500,546,'signed'),),None,',','account-a' if page<=2 else 'account-b'
    if template=='bsb-004' and first[0]<70 and len(words)>1 and words[0].isdigit() and MONTH_EN.fullmatch(words[1]):
        return line[:2],((295,340,'credit'),(365,412,'debit')),(500,555),'.','account-a' if page<=3 else 'account-b'
    if template=='bsb-005' and first[0]<70 and len(words)>2 and words[0].isdigit() and MONTH_FR.fullmatch(words[1]) and re.fullmatch(r'\d{2}',words[2]):
        return line[:3],((285,350,'debit'),(390,455,'credit')),(495,558),',','one'
    return None


def extract(path,template=None):
    path=Path(path); template=template or path.stem.split('-statement')[0]
    if template not in {'bsb-001','bsb-002','bsb-003','bsb-004','bsb-005'}:raise ValueError('Unsupported layout; manual review required')
    rows=[]; skipped=[]
    with fitz.open(path) as doc:
        for pg,page in enumerate(doc,1):
            words=sorted((w for w in page.get_text('words') if 0<w[3]-w[1]<25),key=lambda w:(w[1],w[0]));lines=[]
            for word in words:
                if lines and abs(word[1]-lines[-1][0][1])<=1.8:lines[-1].append(word)
                else:lines.append([word])
            for line in lines:
                line.sort(key=lambda w:w[0]); rule=classify_line(line,template,pg)
                if not rule:continue
                date_ws,cols,balance_col,sep,account=rule
                if template=='bsb-004':
                    account_headers=[]
                    for block in page.get_text('dict')['blocks']:
                        for textline in block.get('lines',[]):
                            text=''.join(span['text'] for span in textline.get('spans',[]))
                            match=re.match(r'^(HKD Current Account|USD Savings Account) — ',text)
                            if match:account_headers.append((textline['bbox'][1],match.group(1)))
                    eligible=[h for h in account_headers if h[0]<date_ws[0][1]]
                    if eligible:account='hkd-current' if max(eligible)[1]=='HKD Current Account' else 'usd-savings'
                    else:
                        skipped.append({'page':pg,'date_evidence':evidence(pg,date_ws),'reason':'cannot establish account section'});continue
                amounts=[(v,ws,direction) for lo,hi,direction in cols if (p:=extract_column(line,lo,hi,sep)) for v,ws in [p]]
                bal=extract_column(line,*balance_col,sep) if balance_col else None
                if len(amounts)!=1 or (balance_col and bal is None):
                    skipped.append({'page':pg,'date_evidence':evidence(pg,date_ws),'reason':'ambiguous or missing amount/balance'});continue
                value,aw,direction=amounts[0]
                if direction=='signed':direction='debit' if value<0 else 'credit'
                ev={'date':evidence(pg,date_ws),'amount':evidence(pg,aw)}
                if bal:ev['balance']=evidence(pg,bal[1])
                rows.append(Transaction(' '.join(w[4] for w in date_ws),str(abs(value) if direction else value),direction,str(bal[0]) if bal else None,ev,account))
    return {'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'template':template,'rows':[asdict(x) for x in rows],'skipped':skipped,'method':'native PDF positions; rules tailored to five published layouts; no OCR or generalization claim'}
