"""Calibrate a conservative abstention threshold on a document-disjoint validation split."""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from payslip_ner import load,matrix,span_metrics,summarize


def score(y,pred):
    emitted=pred!='O'; correct=emitted&(pred==y);gold=y!='O'
    return {'emitted_entity_tokens':int(emitted.sum()),'correct_entity_tokens':int(correct.sum()),'precision':float(correct.sum()/max(1,emitted.sum())),'recall':float(correct.sum()/max(1,gold.sum())),'gold_entity_tokens':int(gold.sum())}


def prediction(model,X):
    d=model.decision_function(X);ids=d.argmax(axis=1);values=np.partition(d,-2,axis=1)[:,-2:];margin=values[:,1]-values[:,0]; return model.classes_[ids],margin


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/raw/payslips'));p.add_argument('--output',type=Path,default=Path('results/payslip_selective.json'));a=p.parse_args()
    train=load(a.root,'train');test=load(a.root,'test');groups=[d['docid'] for d in train];f,v=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=2027).split(train,groups=groups));fit=[train[i] for i in f];val=[train[i] for i in v]
    assert not {d['docid'] for d in fit}&{d['docid'] for d in val};assert not {d['docid'] for d in train}&{d['docid'] for d in test}
    X,y=matrix(fit,True);Xv,yv=matrix(val,True);Xt,yt=matrix(test,True);model=LinearSVC(C=.25,class_weight='balanced',random_state=42,max_iter=15000);start=time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(X,y)
    fit_time=time.monotonic()-start;pv,mv=prediction(model,Xv);pt,mt=prediction(model,Xt)
    thresholds=np.unique(np.quantile(mv[pv!='O'],np.linspace(0,1,101)));eligible=[];curve=[]
    for threshold in thresholds:
        pred=np.where(mv>=threshold,pv,'O');metrics=score(yv,pred);curve.append({'threshold':float(threshold),**metrics})
        if metrics['precision']>=.8 and metrics['emitted_entity_tokens']>=20:eligible.append((metrics['recall'],float(threshold),metrics))
    if eligible:_,threshold,chosen=max(eligible,key=lambda x:(x[0],-x[1]));policy='target_validation_precision_at_least_0.8'
    else:
        threshold=float('inf');chosen=score(yv,np.full_like(pv,'O'));policy='abstain_all_when_validation_target_not_met'
    gated=np.where(mt>=threshold,pt,'O');result={'note':'Train/validation split contains disjoint document IDs. Threshold selected on validation only and applied unchanged to untouched official test. Not a calibrated probability; selection targets token precision, not monetary or credit decision accuracy. No raw records are published.','fit_pages':len(fit),'validation_pages':len(val),'test_pages':len(test),'train_seconds':fit_time,'warning':any(issubclass(w.category,ConvergenceWarning) for w in caught),'policy':policy,'threshold':threshold if np.isfinite(threshold) else None,'validation_baseline':score(yv,pv),'validation_selected':chosen,'test_baseline':{**score(yt,pt),'spans':span_metrics(test,yt,pt)},'test_gated':{**score(yt,gated),'spans':span_metrics(test,yt,gated)},'validation_curve':curve}
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='validation_curve'},indent=2))

if __name__=='__main__':main()
