"""Compare model size, premise framing, number of hypotheses and warm CPU latency."""
import json, time
import numpy as np
from .task_gate_semantic import torch,AutoTokenizer,AutoModelForSequenceClassification,OUT,titles,hypotheses,checkpoint,batches
from .task_gate_challenge import PAIRS
from pathlib import Path

MODELS={
    'xsmall':Path('/tmp/tara-task-gate-xsmall-a150876'),
    'large':checkpoint('MoritzLaurer--deberta-v3-large-zeroshot-v2.0','cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2'),
}
fresh=[s for pair in PAIRS for s in pair]
def main():
    latency={}
    for size,path in MODELS.items():
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        mod=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
        ent=next(k for k,v in mod.config.id2label.items() if v.lower()=='entailment')
        def prob(left,right):
            inp=tok(left,right,truncation=True,padding=True,max_length=192,return_tensors='pt')
            with torch.inference_mode():return mod(**inp).logits.softmax(1)[:,ent].numpy()
        for formatted in (False,True):
            if not formatted and size=='large':continue # identical to cached semantic run
            all_titles=titles+fresh
            if formatted:all_titles=['I wrote this entry on my personal board: '+s for s in all_titles]
            vals=[]
            for hyp in [h for p in hypotheses for h in p]:
                vals.append(np.concatenate([prob(b,[hyp]*len(b)) for b in batches(all_titles)]))
            scores=np.stack(vals,axis=1)
            name=f'nli-{size}-'+('framed' if formatted else 'plain')
            np.save(OUT/(name+'.npy'),scores[:len(titles)])
            np.save(OUT/('challenge-'+name+'.npy'),scores[len(titles):])
            print('saved',name,flush=True)
        for n in (1,3):
            lengths=[]
            h=[h for pair in hypotheses[:n] for h in pair]
            for s in fresh[:13]:
                start=time.perf_counter()
                prob([s]*len(h),h);lengths.append(1000*(time.perf_counter()-start))
            latency[f'{size}-{n}']=dict(median_ms=np.median(lengths[1:]),p90_ms=np.quantile(lengths[1:],.9),n=12)
        del mod
    (OUT/'nli-runtime.json').write_text(json.dumps(latency,indent=1))
if __name__=='__main__':main()
