"""How many examples of a NEW malware family does it take to fix a blind spot?

Train on a balanced sample of known families, then add k labeled domains of a new family and measure
recall on the family's remaining domains and the false-positive rate on unseen legit domains.
Repeats over several random draws and averages. Compares six features vs six + `two_word`.

Usage:  python evaluate_retraining.py [--family nivdort] [--data-home data]
        ->  results/retraining_<family>.csv
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from dga.data import load_pool
from dga.features import FEATURE_NAMES, get_ngram_dict, make_features

warnings.filterwarnings('ignore')
KS = [0, 20, 200, 1000, 4000]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-home', default='data')
    p.add_argument('--family', default='nivdort')
    p.add_argument('--seed', type=int, default=2077868122)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--n-known', type=int, default=10000, help='rows per class in the known-family training sample')
    p.add_argument('--out', default='results')
    a = p.parse_args()

    pool = load_pool(a.data_home)
    ngrams = get_ngram_dict(f'{a.data_home}/d_common_en_words.pickle')
    fam_all = pool[pool.subclass == a.family]
    known_dga = pool[(pool.isDGA == 'dga') & (pool.subclass != a.family)]
    legit = pool[pool.isDGA == 'legit']

    rows = []
    for rep in range(a.repeats):
        seed = a.seed + rep
        legit_s = legit.sample(a.n_known * 2, random_state=seed)
        legit_train, legit_test = legit_s.iloc[:a.n_known], legit_s.iloc[a.n_known:]
        known = pd.concat([legit_train, known_dga.sample(a.n_known, random_state=seed)])
        fam_shuffled = fam_all.sample(frac=1, random_state=seed)
        feats = {t: make_features(t_df['domain'], ngrams) for t, t_df in
                 {'known': known, 'fam': fam_shuffled, 'legit_test': legit_test}.items()}
        half = len(fam_shuffled) // 2          # first half: pool to draw training examples from; second half: test
        for k in [k for k in KS if k <= half]:
            train_X = pd.concat([feats['known'], feats['fam'].iloc[:k]])
            train_y = pd.concat([known['isDGA'], fam_shuffled['isDGA'].iloc[:k]])
            for name, cols in {'six features': FEATURE_NAMES, 'six + two_word': list(feats['known'].columns)}.items():
                m = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1).fit(train_X[cols], train_y)
                rows.append({
                    'new_family_examples': k, 'features': name,
                    'recall_on_new_family': (m.predict(feats['fam'].iloc[half:][cols]) == 'dga').mean(),
                    'false_positive_rate': (m.predict(feats['legit_test'][cols]) == 'dga').mean(),
                })
        print(f'repeat {rep + 1}/{a.repeats} done')

    res = (pd.DataFrame(rows).groupby(['new_family_examples', 'features']).mean().round(4).reset_index())
    print(f'\nFamily: {a.family}  (recall measured on a held-back half of the family)')
    print(res.pivot(index='new_family_examples', columns='features', values='recall_on_new_family'))
    print('\nFalse-positive rate:')
    print(res.pivot(index='new_family_examples', columns='features', values='false_positive_rate'))
    Path(a.out).mkdir(exist_ok=True)
    res.to_csv(Path(a.out) / f'retraining_{a.family}.csv', index=False)


if __name__ == '__main__':
    main()
