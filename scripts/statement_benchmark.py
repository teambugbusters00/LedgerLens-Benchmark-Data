"""Audit bank statement native-layout extraction using independent upstream row-count metadata."""
import argparse,collections,json,sys
from decimal import Decimal
from pathlib import Path
import fitz
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ledgerlens.statement import extract


def evaluate(pdf):
    meta=json.loads((pdf.parent/'statement-info.json').read_text()); extracted=extract(pdf,meta['id']);rows=extracted['rows'];issues=[];transitions=matches=0;prev={};totals=collections.defaultdict(lambda:{'credit':Decimal(0),'debit':Decimal(0)})
    evidence_checks=evidence_matches=0
    with fitz.open(pdf) as doc:
        for i,row in enumerate(rows):
            for field,e in row['evidence'].items():
                evidence_checks+=1;rect=fitz.Rect(e['bbox']);rect=fitz.Rect(rect.x0-.15,rect.y0-.15,rect.x1+.15,rect.y1+.15)
                crop=doc[e['page']-1].get_textbox(rect);a=''.join(crop.split());b=''.join(e['text'].split())
                if b in a:evidence_matches+=1
                else:issues.append({'index':i,'field':field,'reason':'coordinate text mismatch'})
            group=row['account_group'];balance=Decimal(row['balance']) if row['balance'] is not None else None
            if row['direction'] in ('credit','debit'):
                amt=Decimal(row['amount']);totals[group][row['direction']]+=amt
                if group in prev and balance is not None and prev[group] is not None:
                    transitions+=1
                    if prev[group]+(amt if row['direction']=='credit' else -amt)==balance:matches+=1
                    else:issues.append({'index':i,'reason':'running-balance discrepancy'})
            else:issues.append({'index':i,'reason':'direction not established; signed source amount retained'})
            prev[group]=balance
    if meta['transactionCount']!=len(rows):issues.append({'reason':'upstream row-count mismatch; reconcile source before using aggregate'})
    if extracted['skipped']:issues.append({'reason':'unresolved candidate lines'})
    result={'document_id':meta['id'],'pdf_sha256':extracted['source_sha256'],'expected_rows_metadata':meta['transactionCount'],'parsed_candidates':len(rows),'coordinate_checks':evidence_checks,'coordinate_matches':evidence_matches,'balance_transitions':transitions,'balance_matches':matches,'partial_group_sums':{k:{q:str(v) for q,v in vals.items()} for k,vals in totals.items()},'status':'review' if issues else 'internally_consistent_candidates_only','issues':issues,'skipped':extracted['skipped'],'rows':rows}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('datasets/bankstatemently'));p.add_argument('--output',type=Path,default=Path('results/statement_benchmark.json'));a=p.parse_args();result=[evaluate(f) for f in sorted(a.root.rglob('*.pdf'))]
    summary={'documents':len(result),'expected_rows_metadata':sum(x['expected_rows_metadata'] for x in result),'parsed_candidates':sum(x['parsed_candidates'] for x in result),'coordinate_checks':sum(x['coordinate_checks'] for x in result),'coordinate_matches':sum(x['coordinate_matches'] for x in result),'balance_transitions':sum(x['balance_transitions'] for x in result),'balance_matches':sum(x['balance_matches'] for x in result),'requiring_review':sum(x['status']=='review' for x in result)}
    a.output.write_text(json.dumps({'note':'Five external synthetic PDFs used to develop format-specific rules. Counts are metadata not labeled rows; coordinate verification means text exists at location, not correctness of role or amount; balance checks cover consecutive extracted rows only. No held-out-layout or ground-truth transaction accuracy claimed. Signed credit card values are retained without assuming economic direction. Partial totals are not lender-ready.','summary':summary,'documents':result},indent=2)+'\n');print(json.dumps(summary,indent=2));print([(x['document_id'],x['expected_rows_metadata'],x['parsed_candidates'],x['balance_matches'],x['balance_transitions'],len(x['issues'])) for x in result])

if __name__=='__main__':main()
