"""Repartition without labels. Group similar titles or whole board categories for stress tests."""
import argparse
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from .benchmark_retrieval_research import load_data
from .benchmark_stacked_factors import run
from .benchmark_residual_factors import run as residual_run


def group_tasks(mode):
    rows,_,normal=load_data()
    identical = normal[:,None] == normal
    if mode=='families':
        vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit_transform(
            [r['input']['title'] for r in rows])
        connected=(vec@vec.T).toarray() >= .35
    elif mode=='categories':
        cats=np.array([r['input']['category'] or '' for r in rows])
        connected=cats[:,None] == cats
    else: raise ValueError(mode)
    count,gr=connected_components(csr_matrix(connected|identical),directed=False)
    print(mode,count,'groups; largest',max(Counter(gr).values()),flush=True)
    return gr


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['families','categories'])
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    suffix='-'+args.mode
    run(42,args.offline,group_tasks(args.mode),suffix)
    residual_run(42,suffix)
