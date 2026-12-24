# fedlogin-guard

Research code for **"Detecting Fake Federated Login Pages with Transformers"**: a dual-branch
Transformer (URL branch + page-content branch -> fusion -> risk score) compared against
non-neural baselines, with a leakage-aware evaluation.

## Status (be honest in your report)

| Part | State |
|---|---|
| Data loading, splits, URL augmentation, tokenizers, HTML parsing | written and unit-tested |
| Baselines (blocklist, lexical RF, char n-gram LR, content LR, fused LR) + metrics | written and tested (on toy data only) |
| Transformer models + training loop (`models/`, `scripts/train.py`) | written, **not yet run** (torch was unavailable where this was built). `tests/test_models.py` runs once torch is installed |
| Real-data results | **none yet**. Toy numbers are a smoke test, not results |
| Browser extension (pre-keystroke warning) | not built yet |

## Setup

```bash
pip install -e ".[dev,torch]"        # or: pip install -r requirements.txt
pytest -q                            # all 14 tests should pass (model tests need torch)
```

## Data

Download **PhiUSIIL Phishing URL Dataset** (UCI repository, CC BY 4.0) and place the CSV at
`data/raw/PhiUSIIL_Phishing_URL_Dataset.csv`. The loader expects columns `URL` and `label` plus
the page-derived columns listed in `fedlogin/data/content.py`. These names come from the dataset's
published description and were **not verified against the file**; the loader prints the real column
list if something is missing. PhiUSIIL labels 1 = legitimate; the loader flips it so that
1 = phishing everywhere in this repo. Verify that on the dataset page.

PhiUSIIL has no timestamps and no raw HTML. Content features are its page-derived columns turned
into tokens. If you later collect raw HTML from sources you are licensed to use, `html_to_content_text`
parses it (parsing only: no fetching, no script execution).

## Run

```bash
python scripts/run_baselines.py --toy                       # smoke test
python scripts/run_baselines.py                             # real data, baselines
python scripts/train.py -o model.mode=fused                 # main model
python scripts/train.py -o model.mode=url_only              # ablation
python scripts/train.py -o model.mode=content_only          # ablation
python scripts/train.py -o data.split.method=brand          # unseen-brand test
python scripts/train.py -o train.epochs=2 -o data.limit=20000   # quick run
```

Results go to `results/` (JSON with the exact config used). On Colab: upload the folder, enable a
GPU, `pip install -e ".[dev,torch]"`, run the same commands.

## Evaluation rules built in

- Splits are grouped by registered domain, so one domain never appears in both train and test.
  Random row splits inflate phishing results.
- Every threshold (best F1, target recall, target FPR) is chosen on the validation set and only
  *measured* on test.
- Augmentation (look-alike characters, subdomain tricks, hyphens) changes URL strings of training
  phishing rows only. Validation and test are never augmented.
- Reported: ROC-AUC, PR-AUC, precision/recall/F1, FPR, recall at fixed FPR, model latency.

## Known limits

- PhiUSIIL is known to be easy: very high scores are likely, so report the grouped and unseen-brand
  results and compare against the baselines rather than quoting one number.
- The brand label is a keyword match on the URL, a rough proxy.
- Latency here is model-only. A browser extension adds DOM extraction time.
- No synthetic fake-page generator is included on purpose; this repo does not create look-alike
  sign-in pages.
- Consent phishing (malicious OAuth permissions on the genuine provider page) is out of scope for
  this detector.

## Layout

```
configs/default.yaml        all settings
src/fedlogin/data/          urls, content, split, tokenizers, loaders, toy
src/fedlogin/baselines.py   non-neural baselines
src/fedlogin/evaluate.py    metrics and thresholds
src/fedlogin/models/        encoders, fusion, builder, train
scripts/                    run_baselines.py, train.py
tests/
```
