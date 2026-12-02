"""Leave-one-family-out evaluation: for each DGA family, train WITHOUT that family and measure how
many of its domains are still caught (recall), plus the false-positive rate on unseen legit domains.
Compares the six base features against the six + `two_word`.

Usage:  python evaluate_families.py [--data-home data]   ->  results/leave_one_family_out.csv
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from dga.data import load_pool
from dga.features import FEATURE_NAMES, get_ngram_dict, make_features

warnings.filterwarnings('ignore')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-home', default='data')
    p.add_argument('--seed', type=int, default=2077868122)
    p.add_argument('--out', default='results')
    a = p.parse_args()

    pool = load_pool(a.data_home)
    ngrams = get_ngram_dict(f'{a.data_home}/d_common_en_words.pickle')
    print(f'Computing features for {len(pool):,} domains...')
    X = make_features(pool['domain'], ngrams)

    legit_idx = pool.index[pool.isDGA == 'legit']
    legit_train, legit_test = train_test_split(legit_idx, test_size=0.2, random_state=a.seed)
    families = sorted(pool.loc[pool.isDGA == 'dga', 'subclass'].unique())

    feature_sets = {'six features': FEATURE_NAMES, 'six + two_word': list(X.columns)}
    rows = []
    for fam in families:
        fam_idx = pool.index[pool.subclass == fam]
        train_idx = legit_train.append(pool.index[(pool.isDGA == 'dga') & (pool.subclass != fam)])
        for name, cols in feature_sets.items():
            model = RandomForestClassifier(n_estimators=100, random_state=a.seed, n_jobs=-1)
            model.fit(X.loc[train_idx, cols], pool.loc[train_idx, 'isDGA'])
            rows.append({
                'held_out_family': fam,
                'n_domains': len(fam_idx),
                'features': name,
                'recall_on_family': (model.predict(X.loc[fam_idx, cols]) == 'dga').mean(),
                'false_positive_rate': (model.predict(X.loc[legit_test, cols]) == 'dga').mean(),
            })
        print(f'done: {fam}')

    res = pd.DataFrame(rows).round(4)
    wide = res.pivot(index='held_out_family', columns='features', values='recall_on_family')
    print('\nRecall on the held-out family (higher is better):\n', wide)
    print('\nFalse-positive rate on unseen legit domains:\n',
          res.pivot(index='held_out_family', columns='features', values='false_positive_rate'))
    Path(a.out).mkdir(exist_ok=True)
    res.to_csv(Path(a.out) / 'leave_one_family_out.csv', index=False)


if __name__ == '__main__':
    main()
