'use strict';
const $=id=>document.getElementById(id), pct=x=>`${(100*x).toFixed(1)}%`;
const safe=x=>String(x??'—');
function el(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
async function result(name){const r=await fetch(`/api/results/${name}`);if(!r.ok)throw Error(`Missing ${name}`);return r.json()}
function bar(root,label,val,base){const row=el('div',undefined,'barrow'),title=el('span');title.append(el('strong',label),el('span',pct(val)));row.append(title);const t=el('div',undefined,'track'),f=el('div',undefined,`fill${base?' base':''}`);f.style.width=pct(val);t.append(f);row.append(t);root.append(row)}
function kpi(num,label){const c=el('div',undefined,'kpi');c.append(el('b',num),el('span',label));$('kpis').append(c)}
async function main(){const [stmt,ocr,restore,ner,receipts,selective]=await Promise.all(['statement','ocr','restoration','payslips','receipts','selective'].map(result));kpi(stmt.summary.parsed_candidates,'Extracted candidates');kpi(`${stmt.summary.coordinate_matches}/${stmt.summary.coordinate_checks}`,'Source coordinate checks');kpi(`${stmt.summary.balance_matches}/${stmt.summary.balance_transitions}`,'Consecutive balance checks');kpi(ner.test_pages,'Real held-out payslip pages');for(const key of ['clean','blurred','low_res_jpeg']){bar($('ocr'),`${key} · baseline`,ocr.summary[key].recall,true);bar($('ocr'),`${key} · restored`,restore.summary[key].recall,false)}bar($('ner'),'Text context',ner.models.text_context.exact_span.f1,true);bar($('ner'),'Text + layout',ner.models.text_context_layout.exact_span.f1,false);$('ner').append(el('p',`Validation threshold failed to transfer: test token precision ${pct(selective.test_gated.precision)}.`, 'muted'));$('real').textContent=`Real receipt total extraction: ${receipts.summary.raw.correct}/${receipts.summary.raw.labeled} baseline and ${receipts.summary.restored.correct}/${receipts.summary.restored.labeled} restored. Coverage and wrong emissions remain significant limitations.`;
for(const doc of stmt.documents){const opt=el('option',`${doc.document_id} · ${doc.parsed_candidates} candidates`);opt.value=doc.document_id;$('docs').append(opt)}
function showEvidence(doc,row,field){const evidence=row.evidence[field];if(!evidence)return;const img=$('page'),box=$('box');box.style.display='none';$('caption').textContent=`${doc.document_id} · page ${evidence.page} · ${field}: ${evidence.text}`;img.onload=()=>{const scale=img.clientWidth/(img.naturalWidth/2);const [x0,y0,x1,y1]=evidence.bbox;Object.assign(box.style,{left:`${x0*scale}px`,top:`${y0*scale}px`,width:`${(x1-x0)*scale}px`,height:`${(y1-y0)*scale}px`,display:'block'})};img.src=`/api/page/${doc.document_id}/${evidence.page}`;if(img.complete&&img.naturalWidth)img.onload()}
function display(){const doc=stmt.documents.find(x=>x.document_id===$('docs').value);$('rows').replaceChildren();$('status').textContent=`${doc.status.replaceAll('_',' ')} · ${doc.parsed_candidates}/${doc.expected_rows_metadata} metadata-declared rows · ${doc.balance_matches}/${doc.balance_transitions} balance transitions. ${doc.issues.length} review flags.`;for(const [i,row] of doc.rows.entries()){const tr=el('tr');tr.tabIndex=0;for(const f of ['date','amount','direction','balance']){const td=el('td',safe(row[f]));td.addEventListener('click',()=>showEvidence(doc,row,row.evidence[f]?f:'amount'));tr.append(td)}tr.addEventListener('click',()=>{for(const t of $('rows').children)t.classList.remove('active');tr.classList.add('active')});tr.addEventListener('keydown',e=>{if(e.key==='Enter'){showEvidence(doc,row,'amount');tr.classList.add('active')}});$('rows').append(tr);if(i===0)showEvidence(doc,row,'amount')}}$('docs').addEventListener('change',display);display()}
main().catch(e=>{$('status').textContent=e.message});


async function mainV2(){
    const [qa,treasury,ocr,neural,oracle,pilot]=await Promise.all(
        ['finqa','treasury','visual-ocr','visual-neural','vlm-oracle','vlm-pilot'].map(result));
    const qaRoot=$('v2-finqa');
    bar(qaRoot,'BM25 gold-row recall@5',qa.test.bm25.gold_recall_at_5,true);
    bar(qaRoot,'Learned ranker',qa.test.learned.gold_recall_at_5,false);
    qaRoot.append(el('p',qa.test.learned.questions+' test questions; '+qa.distinct_source_pdf_pages.test+' source pages. Retrieval, not answer correctness.', 'muted'));
    const tr=$('v2-treasury'),th=(condition,method)=>treasury.summary.find(r=>r.condition===condition&&r.method===method);
    bar(tr,'Clean · Tesseract raw',th('clean','tesseract_raw').micro_recall,true);
    bar(tr,'Clean · RapidOCR',th('clean','rapidocr').micro_recall,false);
    bar(tr,'Low-res · RapidOCR',th('lowres_jpeg','rapidocr').micro_recall,true);
    bar(tr,'Low-res · Tesseract restored',th('lowres_jpeg','tesseract_restored').micro_recall,false);
    tr.append(el('p','Native PDF numeric strings, not located financial fields. Severe degradation defeats both engines.', 'notice'));
    const n=$('v2-neural'),bh=(data,condition,method)=>data.summary.find(r=>r.layout==='all'&&r.condition===condition&&r.method===method);
    for(const [condition,label] of [['clean','Clean'],['blur','Blur'],['lowres_jpeg','Low-res JPEG']]){
        bar(n,label+' · Tesseract restored',bh(ocr,condition,'ocr_restored').accuracy,true);
        const row=bh(neural,condition,'rapidocr_box');
        bar(n,label+' · RapidOCR + box binding',row.accuracy,false);
    }
    n.append(el('p','Exploratory binding rules were informed by the baseline failures. Synthetic results are not production accuracy.', 'muted'));
    const v=$('v2-vlm'),crop=oracle.records;
    v.append(el('p','Known field-region recognition: '+crop.filter(r=>r.correct).length+'/'+crop.length+' exact values; '+crop.filter(r=>r.emitted&&!r.correct).length+' wrong emitted.', 'notice'));
    v.append(el('p','The field location was supplied to the model. It did not discover that region.','muted'));
    v.append(el('p','Full-page pilot: '+pilot.completed_image_conditions+'/'+pilot.planned_image_conditions+' measured conditions ('+pilot.status.replaceAll('_',' ')+').', 'muted'));
    if(pilot.status==='completed'||pilot.status==='completed_with_errors'){
        for(const condition of ['clean','blur','lowres_jpeg']){
            const rows=pilot.records.filter(x=>x.condition===condition);
            if(rows.length){bar(v,condition+' · whole-page PaddleOCR-VL',rows.filter(x=>x.correct).length/rows.length,false);v.append(el('p',rows.filter(x=>x.emitted&&!x.correct).length+' wrong, '+rows.filter(x=>!x.emitted).length+' abstained.','muted'))}
        }
        v.append(el('p','Four fictional layouts only; single-region OCR applied to the full image, not population accuracy.','muted'));
    }else v.append(el('p','Do not interpret an incomplete pilot as overall model accuracy.','muted'));
    try {
        const real=await result('vlm-treasury-crop'),r=$('v2-real-vlm');
        r.hidden=false;
        r.textContent='Real financial oracle-token recognition: '+real.completed_records+'/'+real.planned_records+' paired outcomes ('+real.status.replaceAll('_',' ')+'). Known native word crops only; not full-page localization.';
        if(real.status==='completed'){
            for(const condition of ['clean','lowres_jpeg']){
                const rr=real.summary.find(x=>x.method==='paddlevl_crop'&&x.condition===condition);
                const b=real.summary.find(x=>x.method==='tesseract_crop'&&x.condition===condition);
                if(rr&&b){bar(r,condition+' · Tesseract',b.accuracy,true);bar(r,condition+' · PaddleOCR-VL',rr.accuracy,false);r.append(el('p',`Wrong outputs: Tesseract ${b.wrong}/${b.n}, PaddleOCR-VL ${rr.wrong}/${rr.n}. Abstained: ${b.abstained} and ${rr.abstained}.`,'muted'))}
            }
        }
    } catch (_) { /* This separate experiment is optional until published. */ }
    try {
        const v=await result('vlm-internvl'),r=$('v2-real-vlm');
        r.hidden=false;
        r.append(el('h3','InternVL3 independent general-purpose VLM'));
        r.append(el('p','100 measured oracle crops; matched prior source and case identities, prior pixel hashes unavailable. No full-page accuracy.','muted'));
        for(const row of v.summary){
            bar(r,row.condition+' · InternVL3',row.accuracy,false);
            r.append(el('p',`Wrong outputs: ${row.wrong}/${row.n}; abstained: ${row.abstained}. Mean runner seconds: ${row.mean_seconds.toFixed(2)}.`,'muted'));
        }
        r.append(el('p','Severe low-resolution images: all 50 emitted values were wrong. Do not use this model for unattended extraction of unreadable numbers. Synthetic bank comparison intentionally skipped.','muted'));
    } catch (_) { /* Result absent in earlier checkpoints. */ }
}
mainV2().catch(e=>{$('v2-status').textContent='Expanded research results not available: '+e.message});
