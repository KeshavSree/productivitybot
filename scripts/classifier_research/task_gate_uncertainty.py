"""Paired cluster bootstrap on the same 64 title families, conditional on the frozen labels."""
import numpy as np
from .task_gate_data import OUT,y,groups,save,cats
from .task_gate_scorecard import predictions
def main():
    pred=predictions(42);g=np.unique(groups);rng=np.random.default_rng(812)
    weights=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=10000)
    def by_group(arr):return np.array([arr[groups==family].sum() for family in g])
    counts=weights@by_group(np.ones(len(y)))
    pos=weights@by_group(y);neg=counts-pos;ok=(pos>0)&(neg>0)
    result={};base=pred['Structural rule']==y
    selected=['Rule then DeBERTa','Rule then Qwen short','Rule then POS syntax logistic','Structural rule',
              'Aux shape SVM w0.25','Gate NLI large plain pair1','Residual NLI all','Qwen rubric']
    for name in selected:
        p=pred[name];acc=(weights@by_group(p==y))/counts
        diff=(weights@by_group((p==y).astype(int)-base.astype(int)))/counts
        tpr=(weights[ok]@by_group((y==1)&p))/pos[ok];tnr=(weights[ok]@by_group((y==0)&~p))/neg[ok]
        def interval(v):return [float(a) for a in np.quantile(v,[.025,.975])]
        result[name]=dict(accuracy_interval=interval(acc),balanced_interval=interval((tpr+tnr)/2),
                         delta_vs_rules_interval=interval(diff))
    save('uncertainty.json',result)
    notes={}
    for c in sorted(set(cats)):
        mask=np.array(cats)==c
        notes[c]=dict(n=int(mask.sum()),notes=int(sum(1-y[mask])),
                      errors={n:int(sum((pred[n]!=y)&mask)) for n in selected})
    save('category-errors.json',notes)
if __name__=='__main__':main()
