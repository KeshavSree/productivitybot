"""Offline grouped cross-validation on Tara's human-labeled task factors."""
import argparse
import json
import re
import unicodedata
import warnings
from collections import Counter

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

MODELS = {
    'Majority': DummyClassifier(strategy='most_frequent'),
    'Category only': LogisticRegression(C=4),
    'Naive Bayes': ComplementNB(),
    'Nearest neighbors': KNeighborsClassifier(n_neighbors=5, weights='distance', metric='cosine'),
    'Logistic regression': LogisticRegression(C=4),
    'Linear SVM': LinearSVC(random_state=42),
    'Random forest': RandomForestClassifier(n_estimators=200, random_state=42),
    'Extra trees': ExtraTreesClassifier(n_estimators=200, random_state=42),
    'Neural net (32)': MLPClassifier(hidden_layer_sizes=(32,), solver='lbfgs', max_iter=300, random_state=42),
    'Neural net (32, 16)': MLPClassifier(hidden_layer_sizes=(32,16), solver='lbfgs', max_iter=300, random_state=42),
}


def benchmark(data):
    examples = data['examples']
    factors = list(data['rubric'])
    x = np.array([[row['input']['title'], row['input']['category'] or ''] for row in examples])
    y = np.array([[row['expected'][factor] for factor in factors] for row in examples])
    groups = [re.sub(r'[\W_]+', ' ', unicodedata.normalize('NFKC', title).casefold()).strip() for title in x[:, 0]]
    guesses = {name: np.empty_like(y) for name in MODELS}
    for train, test in GroupKFold(n_splits=5, shuffle=True, random_state=42).split(x, groups=groups):
        features = ColumnTransformer([
            ('category', OneHotEncoder(handle_unknown='ignore'), [1]),
            ('words', TfidfVectorizer(ngram_range=(1, 2)), 0),
            ('chars', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)), 0),
        ], sparse_threshold=1.0)
        a = features.fit_transform(x[train])
        b = features.transform(x[test])
        for name, model in MODELS.items():
            columns = features.output_indices_['category'] if name == 'Category only' else slice(None)
            for i in range(len(factors)):
                estimator = clone(model).fit(a[:, columns], y[train, i])
                guesses[name][test, i] = estimator.predict(b[:, columns])
    print(f'{len(x)} tasks, {len(set(groups))} normalized titles; factors: {factors}')
    print('model | factor counts | total | all three | mean macro F1 | private hits/predicted')
    for name, prediction in guesses.items():
        correct = prediction == y
        macro = np.mean([f1_score(y[:, i], prediction[:, i], average='macro', zero_division=0)
                         for i in range(len(factors))])
        private = prediction[:, factors.index('risk')] == 'Private'
        print(name, correct.sum(axis=0), correct.sum(), correct.all(axis=1).sum(),
              round(macro, 3), (private & (y[:, factors.index('risk')] == 'Private')).sum(), private.sum(), sep=' | ')
    print('Risk distribution:', dict(Counter(y[:, factors.index('risk')])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    args = parser.parse_args()
    with open(args.dataset) as stream, warnings.catch_warnings():
        warnings.simplefilter('once', ConvergenceWarning)
        benchmark(json.load(stream))
