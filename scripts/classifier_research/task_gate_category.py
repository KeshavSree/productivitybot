"""Replay the same titles as if the downstream board category were not yet assigned."""
import sys
import numpy as np
from .task_gate_data import OUT,cats,titles,y,seeds,splits,save,masked

def embed():
    from .task_gate_semantic import checkpoint,AutoModel,AutoTokenizer,torch,batches
    p=checkpoint('thenlper--gte-large','4bef63f39fcc5e2d6b0aae83089f307af4970164')
    model=AutoModel.from_pretrained(p,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
    out=[]
    for batch in batches([f'{s} [Category: Inbox]' for s in titles]):
        inp=tok(batch,padding=True,truncation=True,max_length=160,return_tensors='pt')
        with torch.inference_mode():
            h=model(**inp).last_hidden_state;w=inp.attention_mask[:,:,None]
            out.append(torch.nn.functional.normalize((h*w).sum(1)/w.sum(1),dim=1).numpy())
    np.save(OUT/'incoming-gte.npy',np.vstack(out))
def main():
    from .task_gate_benchmark import logistic,vector,Xshape
    from scipy.sparse import hstack
    from sklearn.preprocessing import OneHotEncoder,normalize
    from threadpoolctl import threadpool_limits
    cc=np.array(cats)[:,None];masked_text=list(map(masked,titles));gte=np.load(OUT/'gte.npz')['full'];incoming=np.load(OUT/'incoming-gte.npy')
    results={}
    with threadpool_limits(limits=1):
        for seed in seeds:
            pred={}
            for tr,te in splits(seed):
                encoder=OneHotEncoder(handle_unknown='ignore')
                a=encoder.fit_transform(cc[tr]);b=encoder.transform(np.array(['Inbox']*len(te))[:,None])
                word=vector(tr,te,masked_text,ngram_range=(1,2));char=vector(tr,te,masked_text,analyzer='char_wb',ngram_range=(2,5))
                mat=(hstack([word[0],char[0],a]).tocsr(),hstack([word[1],char[1],b]).tocsr())
                center=gte[tr].mean(0)
                for name,left,right,c in [('Category only',a,b,5),('Word + character + category logistic',*mat,5),
                         ('Text + structure + category logistic',hstack([mat[0],Xshape[tr]]),hstack([mat[1],Xshape[te]]),5),
                         ('Title + category GTE logistic',normalize(gte[tr]-center),normalize(incoming[te]-center),7)]:
                    p=logistic(c).fit(left,y[tr]).predict(right)
                    pred.setdefault(name,np.zeros(len(y),bool))[te]=p
            results[str(seed)]={n:p.tolist() for n,p in pred.items()}
    save('incoming-category.json',results)
if __name__=='__main__':
    embed() if '--embed' in sys.argv else main()
