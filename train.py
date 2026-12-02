"""Reproduce the results table: train four classifiers (plus scaled SVM/KNN), then test on a
held-out DGA family. Usage:  python train.py [--data-home data] [--holdout-family nivdort]"""
import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn import metrics, svm, tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dga.data import load_pool, make_dataset
from dga.features import add_features, get_ngram_dict

warnings.filterwarnings('ignore')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-home', default='data')
    p.add_argument('--seed', type=int, default=2077868122)
    p.add_argument('--holdout-family', default='nivdort')
    p.add_argument('--test-size', type=float, default=0.25)
    p.add_argument('--out', default='results')
    a = p.parse_args()

    ngrams = get_ngram_dict(f'{a.data_home}/d_common_en_words.pickle')
    df, holdout_df = make_dataset(load_pool(a.data_home), a.seed, a.holdout_family)
    X, y = add_features(df['domain'], ngrams), df['isDGA']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=a.test_size, random_state=a.seed, stratify=y)

    models = {
        'Decision Tree': tree.DecisionTreeClassifier(random_state=a.seed),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=a.seed),
        'SVM': svm.SVC(random_state=a.seed),
        'KNN': KNeighborsClassifier(),
        'SVM (scaled)': make_pipeline(StandardScaler(), svm.SVC(random_state=a.seed)),
        'KNN (scaled)': make_pipeline(StandardScaler(), KNeighborsClassifier()),
    }
    X_hold = add_features(holdout_df['domain'], ngrams)

    rows = []
    for name, model in models.items():
        pred = model.fit(X_train, y_train).predict(X_test)
        rows.append({
            'model': name,
            'accuracy': metrics.accuracy_score(y_test, pred),
            'dga_precision': metrics.precision_score(y_test, pred, pos_label='dga'),
            'dga_recall': metrics.recall_score(y_test, pred, pos_label='dga'),
            'macro_f1': metrics.f1_score(y_test, pred, average='macro'),
            f'recall_on_{a.holdout_family}': (model.predict(X_hold) == 'dga').mean(),
        })
    results = pd.DataFrame(rows).set_index('model').round(4)
    print(results)

    Path(a.out).mkdir(exist_ok=True)
    results.to_csv(Path(a.out) / 'metrics.csv')


if __name__ == '__main__':
    main()
