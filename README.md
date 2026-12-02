# DGA Domain Detection

[![tests](https://github.com/ege-boop/dga-domain-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/ege-boop/dga-domain-detection/actions)

Detecting malware domains from the **domain name alone**. Many malware families use a *Domain Generation Algorithm (DGA)* to produce thousands of pseudo-random domains for reaching their command-and-control server, so blocklists can't keep up. This project builds classifiers that flag those domains from string features only, explains their predictions, and tests what happens when a **new malware family** appears that the model never saw.

**Stack:** Python, pandas, scikit-learn, SHAP, LIME, matplotlib/seaborn, joblib, pytest

## Key findings

- **Best model:** KNN with feature scaling, **0.961 macro F1** (DGA precision 0.971, recall 0.950) on known families.
- **Scaling matters** for distance-based models: SVM went from 0.879 to 0.958 macro F1, KNN from 0.929 to 0.961. Tree models don't need it.
- **Blind spot:** on a malware family held out of training (`nivdort`, which joins two real English words like `lookhappy`), recall collapsed to **0.7% to 7%** for every model, versus 90% to 95% on known families.
- **Leave-one-family-out test (all 7 families):** most unseen families are still caught (`goz`, `newgoz`, `gameoverdga`, `bamital` above 97%), but `necurs` drops to 62% and `nivdort` to 3%.
- **A negative result worth knowing:** my `two_word` feature does *not* help on unseen `nivdort` (3.0% to 1.4% recall), because two real words look legit to a model that never saw a DGA do that. It does cut false positives on legit domains from 4–12% to 3–8%.
- **Retraining isn't a quick fix:** adding labeled `nivdort` examples barely helps until there are about 1,000 of them, and by then false positives on legit domains have risen to 7–10%. Better features are needed, not just more data.

## Approach

1. **Six features** computed from the domain string: length, digit count, Shannon entropy, vowel/consonant ratio, position of the first digit, and an English n-gram score (how "word-like" the string is). Following [Schiavoni et al. 2014](https://seclab.cs.ucsb.edu/files/publications/Schiavoni2014Phoenix_DGA-Based.pdf).
2. **Four classifiers** (Decision Tree, Random Forest, SVM, KNN) on a balanced sample of 4,000 domains, 75/25 stratified split, plus scaled SVM and KNN.
3. **Explainability:** MDI vs. permutation importance, plus SHAP and LIME on a single prediction.
4. **Unseen-family test:** one DGA family is removed from training entirely, and 300 of its domains are used only for evaluation.
5. **Follow-up feature:** `two_word`, which looks for domains made of two joined real words.

## Results

**Test set (1,000 domains) and recall on the held-out family:**

| Model | Accuracy | DGA precision | DGA recall | Macro F1 | Recall on unseen `nivdort` |
|---|---|---|---|---|---|
| Decision Tree | 0.933 | 0.932 | 0.934 | 0.933 | 0.027 |
| Random Forest | 0.955 | 0.963 | 0.946 | 0.955 | 0.007 |
| SVM | 0.879 | 0.864 | 0.900 | 0.879 | 0.070 |
| KNN | 0.929 | 0.923 | 0.936 | 0.929 | 0.043 |
| SVM (scaled) | 0.958 | 0.971 | 0.944 | 0.958 | 0.007 |
| **KNN (scaled)** | **0.961** | **0.971** | **0.950** | **0.961** | 0.023 |

(Also in [`results/metrics.csv`](results/metrics.csv).)

**Which features matter.** `ngrams` (r = -0.73), `entropy` (+0.65) and `length` (+0.63) correlate most with the label. Permutation importance ranks `ngrams` (0.243) and `length` (0.113) far above the rest. `entropy` scores high on MDI but near zero on permutation importance because it overlaps with `length` (r = 0.85).

<p align="center">
  <img src="assets/correlation_with_target.png" width="45%" alt="Feature correlation with the DGA label">
  <img src="assets/feature_importance.png" width="52%" alt="MDI vs permutation importance">
</p>

**Explaining one prediction.** SHAP for the legitimate domain `blackbaud` (Random Forest, P(dga) = 0.21): its short length (9) and ordinary vowel ratio push it toward "legit".

<p align="center"><img src="assets/shap_explanation.png" width="60%" alt="SHAP waterfall for one prediction"></p>

**Follow-up: the `two_word` feature.** It scores the best split of a domain into two parts by English n-grams. On a random 80/20 split of the full 155,000-domain pool it raised Random Forest macro F1 from 0.888 to 0.913. The next two experiments test whether that carries over to unseen families.

### Leave-one-family-out (`evaluate_families.py`)
Each family is removed from training in turn (Random Forest, trained on all other families plus legit domains):

| Held-out family | Recall, six features | Recall, six + `two_word` |
|---|---|---|
| gameoverdga | 1.000 | 1.000 |
| newgoz | 1.000 | 1.000 |
| goz | 0.981 | 0.984 |
| bamital | 0.983 | 0.977 |
| cryptolocker | 0.838 | 0.836 |
| necurs | 0.620 | 0.622 |
| **nivdort** | **0.030** | **0.014** |
| *False-positive rate on unseen legit domains* | *4.1% to 12.4%* | *3.3% to 7.8%* |

The six features generalize to most families. `nivdort` (two joined English words) is the real blind spot, and `two_word` doesn't fix it: a feature that is high for both legit domains and `nivdort` can't separate them unless the model has seen labeled examples. Its benefit is fewer false positives.

### How many examples of a new family does it take? (`evaluate_retraining.py`)
Add *k* labeled `nivdort` domains to the training data and measure recall on a held-back half of the family (mean of 3 random draws):

| `nivdort` examples added | Recall, six features | Recall, six + `two_word` | False positives, six | False positives, + `two_word` |
|---|---|---|---|---|
| 0 | 0.022 | 0.013 | 3.9% | 3.4% |
| 200 | 0.075 | 0.029 | 5.3% | 3.6% |
| 1,000 | 0.267 | 0.214 | 10.3% | 6.6% |
| 4,000 | 0.568 | 0.679 | 20.2% | 18.1% |

Recall only climbs once thousands of examples are available, and false positives climb with it. That is a feature ceiling, not just a data shortage; `two_word` gives a modest gain only at the largest sample.

## Try it on your own domains

```bash
python predict.py google.com xzjbyptwgkrxsonvsuohtcdeakj.ru http://www.example.co.uk/page
python predict.py --file domains.txt
```

The first run trains a Random Forest on all of `data/` (about 40 seconds) and caches it in `models/`. It prints the extracted name, `P(dga)` and a label. This final model is trained on *all* families, so it is a demo, not the held-out evaluation above. Name extraction knows common two-part suffixes like `co.uk`, but not the full public suffix list.

## Limitations and next steps

- Only the registered name is used, with no DNS or traffic context, so word-based DGAs like `nivdort` are inherently hard.
- A dictionary-based feature (segmenting a domain into real words and scoring word frequency) is the obvious next step for `nivdort`-style families; I only had n-gram counts, not a word list.
- Features are hand-built. A character-level sequence model (e.g. LSTM) could be compared against them.
- The sample sizes per family differ a lot (`cryptolocker` 36k vs. `bamital` 2k), so a class-weighted or per-family-balanced setup could change the numbers.

## Project structure

```
dga/features.py        feature functions (entropy, n-gram score, two_word, ...)
dga/data.py            builds the balanced sample and the held-out family
dga/inference.py       trains the final model, extracts names, classifies domains
train.py               reproduces the main results table -> results/metrics.csv
evaluate_families.py   leave-one-family-out test -> results/leave_one_family_out.csv
evaluate_retraining.py how many examples of a new family fix a blind spot -> results/retraining_nivdort.csv
predict.py             classify your own domains (CLI)
dga_detection.ipynb    full walkthrough with plots, SHAP and LIME (outputs saved)
tests/                 unit tests (no data files needed)
data/                  put the data files here (not tracked, see below)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                    # unit tests, no data needed
python train.py                     # reproduce the results table (needs data/)
python evaluate_families.py         # leave-one-family-out (a few minutes)
python evaluate_retraining.py       # retraining study (a few minutes)
jupyter notebook dga_detection.ipynb
```

## Data

The labeled dataset is **not** included in this repo, and I don't redistribute it. To re-run the scripts or the notebook, place these files in `data/`:

- `dga_pool.csv`: 155,000 labeled domains with columns `isDGA` (`dga`/`legit`), `domain`, `host`, `subclass` (malware family, or `alexa`/`legit`)
- `d_common_en_words.pickle`: a `Counter` of 1-, 2- and 3-gram counts from the 10,000 most common English words

The random seed is fixed, so results are reproducible given the same data.

## References

- Schiavoni et al., 2014. *Phoenix: DGA-based Botnet Tracking and Intelligence*.
- Woodbridge et al., 2016. [*Predicting Domain Generation Algorithms with Long Short-Term Memory Networks*](https://arxiv.org/abs/1611.00791).

## License

MIT, see [LICENSE](LICENSE).