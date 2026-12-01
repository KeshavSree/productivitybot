"""Build checked aggregate tables, private out-of-fold predictions, and error audits."""
import csv,json
import numpy as np
from sklearn.metrics import confusion_matrix,balanced_accuracy_score
from .task_gate_data import OUT,y,rows,titles,cats,seeds,splits,groups,save
from .task_gate_benchmark import structure,rule_score,metrics
from .task_gate_challenge import PAIRS,CONFLICT_PAIRS

def get(n):return json.loads((OUT/n).read_text())
MINILM={'frozen':'MiniLM frozen ridge','direct':'MiniLM supervised tuning','contrastive':'MiniLM contrastive tuning'}
QWEN={'short':'Qwen short','rubric':'Qwen rubric','near4':'Qwen closest four','balanced4':'Qwen balanced four'}
SKIP={'Rules only','Qwen short only','Qwen rubric only','NLI mean only'}
def nli_cost(challenge=False):
    prefix='challenge-' if challenge else ''
    text=[s for p in PAIRS for s in p] if challenge else titles
    rule=np.array([rule_score(structure(s)) for s in text])
    result={}
    for model in ('large','xsmall'):
        for frame in ('plain','framed'):
            name=f'nli-{model}-{frame}.npy' if (model,frame)!=('large','plain') else 'nli.npy'
            mat=np.load(OUT/(prefix+name))
            parts=mat[:,::2]-mat[:,1::2]
            for j,x in enumerate([*parts.T,parts.mean(1)],start=1):
                if (model,frame,j)==('large','plain',4):continue # already reported
                n=f'Gate NLI {model} {frame} '+('mean' if j==4 else f'pair{j}')
                result[n]=np.where(rule<0,False,np.where(rule==1,True,x>0))
    return result
def predictions(seed):
    res={k:np.asarray(v)>0 for k,v in get(f'margins-{seed}.json').items()}
    for group in ('policies','augment','pos','residual','early','vote'):
        res.update({n:np.asarray(p,dtype=bool) for n,p in get(f'{group}-{seed}.json').items() if n not in SKIP})
    if (OUT/f'smol-{seed}.json').exists():res.update({n:np.array(p,bool) for n,p in get(f'smol-{seed}.json').items()})
    for k,n in MINILM.items():res[n]=np.array(get(f'minilm-{k}-{seed}.json'))>0
    for k,n in QWEN.items():
        s=42 if k in ('short','rubric') else seed; path=f'qwen-{k}-{s}.json'
        if (OUT/path).exists():res[n]=np.array(get(path),bool)
    res.update(nli_cost())
    if (OUT/'conflicts.json').exists():
        k='Conflict-aware rule then DeBERTa';res[k]=np.array(get('conflicts.json')['real']['preds'][k],bool)
    return res
def challenges():
    res={}
    for gr in ('policies','augment','pos','residual','early','vote'):
        res.update({n:np.asarray(v,bool) for n,v in get(f'challenge-{gr}.json').items()})
    if (OUT/'challenge-smol.json').exists():res.update({n:np.array(p,bool) for n,p in get('challenge-smol.json').items()})
    for k,n in MINILM.items():res[n]=np.array(get(f'challenge-minilm-{k}.json'))>0
    for k,n in QWEN.items():
        name=f'challenge-qwen-{k}.json'
        if (OUT/name).exists():res[n]=np.array(get(name),bool)
    res['Structural rule']=res['Rules only'];res['Always task']=np.ones(len(PAIRS)*2,bool)
    res['DeBERTa rubric mean']=res['NLI mean only']
    res.update(nli_cost(True))
    if (OUT/'challenge-classical.json').exists():res.update({n:np.asarray(p,bool) for n,p in get('challenge-classical.json').items()})
    if (OUT/'conflicts.json').exists():
        k='Conflict-aware rule then DeBERTa';res[k]=np.array(get('conflicts.json')['challenge']['preds'][k],bool)
    return res
def conflicts():
    res=dict(get('conflicts.json')['conflict']['preds'])
    res.update(get('conflict-vote.json'));res.update(get('conflict-smol.json'))
    for kind in ('short','rubric'):
        res[QWEN[kind]]=get(f'conflict-qwen-{kind}.json')
    text=[s for pair in CONFLICT_PAIRS for s in pair]
    res['Structural rule']=[rule_score(structure(s))>0 for s in text]
    res['Always task']=[True]*len(text)
    return {n:np.array(v,bool) for n,v in res.items()}

def checked(ytrue,p):
    assert len(ytrue)==len(p) and p.dtype==bool
    tn,fp,fn,tp=confusion_matrix(ytrue,p,labels=[0,1]).ravel()
    m=metrics(ytrue,p)
    assert (m['allowed_ideas'],m['skipped_tasks'],m['correct'])==(fp,fn,tp+tn)
    assert abs(m['balanced']-balanced_accuracy_score(ytrue,p))<1e-10
    return m
def csvfile(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def main():
    pred={s:predictions(s) for s in seeds};challenge=challenges();ref=np.tile([1,0],len(PAIRS))
    hard=conflicts();hard_truth=np.tile([1,0],len(CONFLICT_PAIRS))
    shift=get('category-shift.json') if (OUT/'category-shift.json').exists() else {}
    audit=[];scores=[]
    for name in pred[42]:
        each={s:checked(y,p[name]) for s,p in pred.items() if name in p}
        primary=each[42]
        by_seed=np.stack([pred[s][name] for s in each])
        unstable=int((by_seed.min(0)!=by_seed.max(0)).sum())
        item={'method':name,'correct_of_85':primary['correct'],'ideas_passed_of_16':primary['allowed_ideas'],
            'tasks_skipped_of_69':primary['skipped_tasks'],'primary_balanced_pct':round(100*primary['balanced'],2),
            'five_split_plans_available':len(each),'mean_correct':round(np.mean([m['correct'] for m in each.values()]),2),
            'min_correct':min(m['correct'] for m in each.values()),'max_correct':max(m['correct'] for m in each.values()),
            'mean_accuracy_pct':round(100*np.mean([m['accuracy'] for m in each.values()]),2),
            'mean_balanced_pct':round(100*np.mean([m['balanced'] for m in each.values()]),2),
            'unstable_titles_across_split_plans':unstable,
            'mean_macro_f1_pct':round(100*np.mean([m['macro_f1'] for m in each.values()]),2),
            'synthetic_correct_of_40':'','both_in_pair_correct_of_20':'','conflict_controls_correct_of_32':'','category_shift_correct_of_85':''}
        if name in challenge:
            p=challenge[name];item['synthetic_correct_of_40']=checked(ref,p)['correct']
            item['both_in_pair_correct_of_20']=int((p==ref).reshape(-1,2).all(1).sum())
        if name in hard:item['conflict_controls_correct_of_32']=checked(hard_truth,hard[name])['correct']
        if name in shift:item['category_shift_correct_of_85']=checked(y,np.asarray(shift[name],bool))['correct']
        scores.append(item)
        for s,preds in pred.items():
            if name not in preds:continue
            for i,guess in enumerate(preds[name]):
                audit.append(dict(method=name,split_seed=s,row=rows[i]['source_row'],
                                 title=titles[i],category=cats[i],true='Task' if y[i] else 'Non-task',
                                 predicted='Task' if guess else 'Non-task'))
    scores.sort(key=lambda x:(-x['mean_balanced_pct'],-x['mean_accuracy_pct'],x['method']))
    csvfile(OUT/'scorecard.csv',scores);csvfile(OUT/'predictions.csv',audit)
    print(len(scores),'configurations;',len(audit),'prediction rows.')
if __name__=='__main__':main()
