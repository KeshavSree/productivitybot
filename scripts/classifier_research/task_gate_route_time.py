"""Time the concrete three-pair CPU path on fallback entries, checking decision parity."""
import time,json
import numpy as np
from .task_gate_data import OUT,titles
from .task_gate_semantic import checkpoint,AutoModelForSequenceClassification,AutoTokenizer,torch,hypotheses
def main(all_titles=False):
    # The 21 eligible ids are exported from the established, frozen structural gate.
    ids=list(range(len(titles))) if all_titles else json.loads((OUT/'fallback-ids.json').read_text())
    start=time.monotonic()
    path=checkpoint('MoritzLaurer--deberta-v3-large-zeroshot-v2.0','cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2')
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    ent=next(k for k,v in model.config.id2label.items() if v.lower()=='entailment')
    load_ms=1000*(time.monotonic()-start);hs=[h for pair in hypotheses for h in pair]
    def infer(s):
        inp=tok([s]*len(hs),hs,return_tensors='pt',padding=True,truncation=True,max_length=192)
        with torch.inference_mode():return model(**inp).logits.softmax(1)[:,ent].numpy()
    infer('Schedule a ferry ride');times=[]; ok=True;raw=np.load(OUT/'nli.npy')
    for i in ids:
        start=time.perf_counter();scores=infer(titles[i]);times.append((time.perf_counter()-start)*1000)
        ok=bool(ok and ((scores[::2]-scores[1::2]).mean()>0)==((raw[i,::2]-raw[i,1::2]).mean()>0))
    assert ok
    result=dict(load_ms=load_ms,n=len(times),fallback_median_ms=np.median(times),
                fallback_p90_ms=np.quantile(times,.9),amortized_ms=sum(times)/len(titles),
                max_ms=max(times),same_decisions=ok)
    if all_titles:
        pos=np.array(json.loads((OUT/'pos-42.json').read_text())['Rule then POS syntax logistic'])
        svm=np.array(json.loads((OUT/'augment-42.json').read_text())['Aux shape SVM w0.25'])
        residual=np.array(json.loads((OUT/'residual-42.json').read_text())['Residual text/shape all'])
        fallback=json.loads((OUT/'fallback-ids.json').read_text())
        disagree=[i for i in fallback if len({pos[i],svm[i],residual[i]})>1]
        result['secondary_compute_total_seconds']={name:sum(times[i] for i in indexes)/1000
             for name,indexes in [('all_85',ids),('rule_routed_21',fallback),('disagreements_9',disagree)]}
    path='full-runtime.json' if all_titles else 'routed-runtime.json'
    (OUT/path).write_text(json.dumps(result))
if __name__=='__main__':
    import sys
    main('--all' in sys.argv)
