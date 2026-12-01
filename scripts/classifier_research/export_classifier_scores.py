"""Build an aggregate-only leaderboard; verify every score from its 79 individual predictions."""
import csv
import json
import re
from pathlib import Path
from sklearn.metrics import f1_score
from .benchmark_retrieval_research import DATA,load_data,metrics

DEST=DATA.parents[1]/'docs'/'classifier-research-scores.csv'
COLUMNS=['method','seed','split','tasks','capability','context','risk','correct_of_237',
         'accuracy_pct','exact_tasks','private_hits','private_flags','mean_macro_f1']


def export():
    rows,rubric,_=load_data()
    ids=[r['id'] for r in rows]
    table=[]
    for path in sorted(DATA.glob('research-*.json')):
        obj=json.loads(path.read_text())
        if 'metrics' not in obj or 'predictions' not in obj:continue
        assert ids==obj['ids']
        stem=path.stem[len('research-'):]
        if stem.startswith('scores-'):stem=stem.removesuffix('-12')
        match=re.fullmatch(r'(.+?)-(\d+)(?:-(families|categories))?',stem)
        if not match:raise ValueError(path)
        name,seed,split=match.groups()
        guesses=obj['predictions']
        nested=isinstance(guesses,dict)
        for variant,pred in (guesses if nested else {'':guesses}).items():
            m=metrics(rows,pred)
            stored=obj['metrics'][variant] if nested else obj['metrics']
            assert m==stored,(path,variant,m,stored)
            total=sum(m[f] for f in rubric)
            macro=[]
            for f in rubric:
                y=[r['expected'][f] for r in rows]
                macro.append(f1_score(y,[p[f] for p in pred],labels=sorted(set(y)),average='macro',zero_division=0))
            table.append(dict(zip(COLUMNS,[name+(' / '+variant if nested else ''),int(seed),split or 'normalized titles',
                            len(rows),*[m[f] for f in rubric],total,round(100*total/(len(rows)*len(rubric)),2),
                            m['exact'],m['hits'],m['flagged'],round(sum(macro)/len(macro),4)],strict=True)))
    with DEST.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(sorted(table,key=lambda r:(r['split']!='normalized titles',r['split'],r['seed']!=42,r['seed'],-r['correct_of_237'],r['method'])))
    print('Verified',len(table),'rows,',len({r['method'] for r in table}),'distinct scored methods and controls.')


if __name__=='__main__':export()
