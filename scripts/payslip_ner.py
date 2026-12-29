"""Train and test real document NER baselines from official PAYSLIPS annotations."""
import argparse, collections, json, re, time, warnings
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score
import sklearn


def shape(word):
    return re.sub(r'([aAd9])\1+',r'\1', ''.join('9' if c.isdigit() else 'A' if c.isupper() else 'a' if c.islower() else c for c in word))[:30]


def features(words,boxes,pos,layout):
    word=words[pos]; lower=word.lower(); f={'word='+lower[:80]:1,'shape='+shape(word):1,'suffix='+lower[-4:]:1,'prefix='+lower[:4]:1}
    for k in (-2,-1,1,2):
        if 0<=pos+k<len(words):
            x=words[pos+k]; f[f'context{k}='+x.lower()[:60]]=1; f[f'shape{k}='+shape(x)]=1
    if layout:
        b=boxes[pos]; x0,y0,x1,y1=(float(v)/1000 for v in b)
        for name,val in [('x',x0),('y',y0),('w',x1-x0),('h',y1-y0)]:
            f[name]=val; f[f'{name}_bucket={int(val*20)}']=1
        # Nearby left-hand labels often identify what a monetary token means.
        for k in range(max(0,pos-6),min(len(words),pos+7)):
            if k!=pos:
                bx=boxes[k]
                if abs((bx[1]+bx[3])-(b[1]+b[3]))<=30 and bx[2]<=b[0]:f['left_label='+words[k].lower()[:60]]=1
    return f


def load(root,split):
    out=[]
    for p in sorted((root/split/'annotations').glob('*.json')):
        d=json.loads(p.read_text()); assert len(d['words'])==len(d['labels'])==len(d['boxes']);out.append(d)
    return out


def matrix(pages,layout):
    H=FeatureHasher(n_features=2**17,input_type='dict',alternate_sign=False)
    X=H.transform(features(d['words'],d['boxes'],i,layout) for d in pages for i in range(len(d['words'])))
    y=np.asarray([str(v) for d in pages for v in d['labels']]);return X,y


def summarize(y,pred):
    labels=sorted(set(y)-{'O','0'});p,r,f,s=precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    return {'token_accuracy':float(accuracy_score(y,pred)),'entity_token_macro_f1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),'entity_token_micro_f1':float(f1_score(y,pred,labels=labels,average='micro',zero_division=0)),'per_label':{label:{'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i]),'support':int(s[i])} for i,label in enumerate(labels)}}


def spans(labels):
    out=set(); active=None
    for i,label in enumerate(list(labels)+['O']):
        label=str(label)
        pref, _, name=label.partition('-')
        if active and (pref!='I' or name!=active[0]):
            out.add((active[0],active[1],i));active=None
        if pref=='B' or (pref=='I' and active is None):active=(name,i)
    return out


def span_metrics(pages,y,pred):
    offset=0; gold_count=pred_count=tp=0
    for d in pages:
        n=len(d['words']);g=spans(y[offset:offset+n]);p=spans(pred[offset:offset+n]);offset+=n
        gold_count+=len(g);pred_count+=len(p);tp+=len(g&p)
    pr=tp/pred_count if pred_count else 0;re=tp/gold_count if gold_count else 0
    return {'gold_spans':gold_count,'predicted_spans':pred_count,'exact_spans':tp,'precision':pr,'recall':re,'f1':2*pr*re/(pr+re) if pr+re else 0}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/raw/payslips'));p.add_argument('--output',type=Path,default=Path('results/payslip_ner.json'));a=p.parse_args()
    train=load(a.root,'train');test=load(a.root,'test');train_ids={d['docid'] for d in train};test_ids={d['docid'] for d in test};overlap=train_ids&test_ids
    if overlap:raise ValueError('Document IDs overlap between source train/test splits')
    results={}
    for name,layout in [('text_context',False),('text_context_layout',True)]:
        X,y=matrix(train,layout);Xt,yt=matrix(test,layout);model=LinearSVC(C=0.25,class_weight='balanced',random_state=42,max_iter=15000);t=time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning);model.fit(X,y)
        fit_sec=time.monotonic()-t;t=time.monotonic();pred=model.predict(Xt);inference=time.monotonic()-t
        results[name]={**summarize(yt,pred),'train_tokens':len(y),'test_tokens':len(yt),'fit_seconds':fit_sec,'inference_seconds':inference,'classes':list(model.classes_),'convergence_warning':any(issubclass(w.category,ConvergenceWarning) for w in caught),'iterations':int(model.n_iter_),'exact_span':span_metrics(test,yt,pred)}
    result={'note':'Real anonymized PAYSLIPS official held-out test pages, token-level BIO tagging and exact BIO span scoring, not independent OCR or verified monetary field accuracy. Fixed model settings; no test-time tuning. No text, identity, or sample predictions published. Layout features come from provided normalized boxes, not independently recognized OCR.','sklearn':sklearn.__version__,'train_pages':len(train),'test_pages':len(test),'train_documents':len(train_ids),'test_documents':len(test_ids),'doc_overlap':len(overlap),'models':results}
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:{m:v for m,v in r.items() if m not in ('per_label','classes')} for k,r in results.items()},indent=2))

if __name__=='__main__':main()
