"""Fit personalized classifiers using only outer-training labels. Tune inside each fold."""
import argparse
import json
from collections import Counter

import numpy as np
from scipy.linalg import solve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .benchmark_retrieval_research import DATA, folds, lexical_kernel, load_data, metrics
from .benchmark_task_signals import save_json, signals


class TaskKernels:
    """Component similarities. Learn vocabulary, signal scaling and class priors on fit rows."""
    def __init__(self, rows, z, train):
        self.lexical = lexical_kernel(rows, train)
        category = np.array([r['input']['category'] or '' for r in rows])
        self.category = (category[:,None] == category).astype(float)
        zs = StandardScaler().fit(z[train]).transform(z)
        self.semantic = rbf_kernel(zs, gamma=1 / (2*z.shape[1]))
        self.linear = zs @ zs.T / z.shape[1]

    def get(self, mode):
        text = .8 * self.lexical + .2 * self.category
        sem = .7 * self.semantic + .3 * self.linear
        if mode == 'text':
            return text
        if mode == 'concepts':
            return sem
        if mode == 'category':
            return self.category
        if mode == 'combined':
            return (sem + text) / 2
        raise ValueError(mode)


def predict_scores(kernels, mode, ridge, tr, te, encoded):
    gram = kernels.get(mode)
    train_kernel = gram[np.ix_(tr, tr)]
    pred_kernel = gram[np.ix_(te, tr)]
    y = encoded[tr]
    prior = y.mean(axis=0)
    # Fit with centered features and a free intercept, including in small/imbalanced folds.
    train_mean = train_kernel.mean(axis=0)
    grand = train_mean.mean()
    centered = train_kernel - train_mean - train_mean[:,None] + grand
    test_centered = pred_kernel - train_mean - pred_kernel.mean(axis=1)[:,None] + grand
    coef = solve(centered + ridge * np.eye(len(tr)), y - prior, assume_a='pos')
    return test_centered @ coef + prior


def inner_predictions(rows, groups, z, encoded, tr, configs, seed):
    result = np.zeros((len(configs), len(rows), encoded.shape[1]))
    inner = GroupKFold(n_splits=4, shuffle=True, random_state=seed)
    for subtr, subte in inner.split(tr, groups=groups[tr]):
        fit, val = tr[subtr], tr[subte]
        assert set(groups[fit]).isdisjoint(groups[val])
        kernels = TaskKernels(rows, z, fit)
        for i,(mode, ridge) in enumerate(configs):
            result[i,val] = predict_scores(kernels, mode, ridge, fit, val, encoded)
    return result


def factor_columns(rubric):
    start = 0
    for name, labels in rubric.items():
        yield name, slice(start,start+len(labels))
        start += len(labels)


def run(seed):
    rows, rubric, groups = load_data()
    z = signals(rows)
    y = np.array([[r['expected'][f] for f in rubric] for r in rows])
    encoded = np.column_stack([y[:,j] == label for j,labels in enumerate(rubric.values()) for label in labels])
    modes = ['text', 'concepts', 'combined', 'category']
    configs = [(m, a) for m in modes for a in (.1, 1., 5.)]
    names = modes + ['nested', 'joint']
    pred = {k:[{} for _ in rows] for k in names}
    held_scores = [{} for _ in rows]
    choices = []
    for fold,(tr,te) in enumerate(folds(rows, groups, seed)):
        assert set(groups[tr]).isdisjoint(groups[te])
        k = TaskKernels(rows, z, tr)
        inner = inner_predictions(rows, groups, z, encoded, tr, configs, seed + fold)
        outer = np.array([predict_scores(k,m,a,tr,te,encoded) for m,a in configs])
        best_by_factor = []
        for j,(name, cols) in enumerate(factor_columns(rubric)):
            labels = np.array(rubric[name])
            logits = inner[:,tr,cols]
            correct = (labels[logits.argmax(axis=2)] == y[tr,j]).sum(axis=1)
            best = np.flatnonzero(correct == correct.max())
            # Break ties using the inner multi-class squared error rather than outside labels.
            brier = ((logits[best]-encoded[tr,cols])**2).mean(axis=(1,2))
            pick = best[np.argmin(brier)]
            best_by_factor.append(int(pick))
            for method in names:
                if method == 'joint':
                    continue
                cfg = pick if method == 'nested' else configs.index((method,1.))
                for idx,score in zip(te,outer[cfg,:,cols],strict=True):
                    pred[method][idx][name] = str(labels[np.argmax(score)])
            for idx,score in zip(te,outer[pick,:,cols],strict=True):
                held_scores[idx][name] = dict(zip(labels.tolist(),score.tolist(),strict=True))
        choices.append([configs[i] for i in best_by_factor])
        # Only permit complete triples that occurred in training. Optimize for exact task match.
        observed = sorted({tuple(y[i]) for i in tr})
        for idx in te:
            triple = max(observed, key=lambda t: sum(held_scores[idx][f][v] for f,v in zip(rubric,t,strict=True)))
            pred['joint'][idx] = dict(zip(rubric,triple,strict=True))
    results = {name: metrics(rows, predictions) for name, predictions in pred.items()}
    save_json(DATA / f'research-personalized-{seed}.json', {
        'ids':[r['id'] for r in rows], 'choices':choices, 'scores':held_scores, 'predictions':pred, 'metrics':results})
    for name, values in results.items():
        print(seed, name, list(values.values()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seeds', nargs='*', type=int, default=[42])
    for seed in parser.parse_args().seeds:
        run(seed)
