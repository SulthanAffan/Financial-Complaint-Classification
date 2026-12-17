# Reproducing the January and February 2025 experiment

Work in a fresh copy of the project. The scripts replace the audit, models and summaries in `experiments/temporal_probe/`. Keep the original copy for comparison.

Follow the [Python 3.13.15 setup instructions](README.md). Run each step from the working copy’s root with the demo environment active. On Windows, use `python` in place of `python3`. Keep the downloaded data and generated files private.

## 1. Check the CFPB export

Open the [CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). Under Full Records, download *CCDB Export January 2025 through February 2025*. Extract `CCDB_Export_9_January_2025_through_February_2025.csv` into the same folder as `app_temporal.py`.

Keep the full export. We check for duplicate text across all products, including those outside our five categories. Saving the CSV in a spreadsheet can change its checksum.

```sh
python3 scripts/audit_source.py
```

The audit checks the file hash, receipt dates and row counts. Continue only if it passes. The original file has 491,908,736 bytes and covers 2025-01-01 through 2025-02-28. The scripts read four columns named `Complaint ID`, `Product`, `Consumer complaint narrative` and `Date received`.

Expected source SHA-256

```text
b1a6a0d3b5f3a09723da8cce28a595342b586aa1629bbc8ed1e103cb295c8b06
```

## 2. Rebuild the v2 subset to exclude earlier cases

We excluded 5,000 complaint IDs from an earlier experiment before sampling January and February. The preparation and evaluation scripts read those IDs from the v2 subset. We left the complaint narratives out of the project, so you need to rebuild that subset locally.

```sh
python3 scripts/prepare_english_subset.py --replay-language reports/language_detection_v2.jsonl
```

The script removes blank text and compares complaints after normalizing case and whitespace. When several rows have the same text and product, it keeps the first. It drops the whole group if the products disagree.

We saved the [language detection results](reports/language_detection_v2.jsonl) for 36,514 candidates and the [manual review decisions](reviews/language_review_en_v2.csv). Replay verifies both files, so keep their line endings intact. Only live detection requires Apple NaturalLanguage and clang.

With seed 42, the script samples 1,000 English complaints per product. Check that `pending_language_review` is zero and that the script prints `subset_sha256`. It writes the verified subset to `experiments/data/complaints_subset_5000_en_v2.csv`.

The temporal scripts look for `data/complaints_subset_5000_en_v2.csv`. Run this command once to check the SHA-256 and copy the file there. It stops if the destination file already exists. In that case, start with a fresh working copy.

```sh
python3 -c "from pathlib import Path; import sys, hashlib; p = Path('experiments/data/complaints_subset_5000_en_v2.csv'); b = p.read_bytes(); digest = hashlib.sha256(b).hexdigest(); print(digest); digest == 'ef6fb11335835a97f68a645cc6c06eb88bbb1e7fa1364453d876e01d9d45367f' or sys.exit('Unexpected subset hash'); Path('data').mkdir(exist_ok=True); Path('data', p.name).open('xb').write(b)"
```

## 3. Split the complaints by month and group

```sh
python3 scripts/prepare_temporal_data.py
```

For each product, we sampled 450 January and 250 February candidates from the remaining complaints. We grouped similar texts using [cosine similarity](scripts/group_and_split.py), [token order and text containment](scripts/group_and_split_v3.py). We also grouped pairs close to the cosine threshold to reduce the chance of similar complaints appearing in different splits. The script imports both helpers.

For January, we used the first fold of a shuffled five-fold `StratifiedGroupKFold` split with seed 42. This kept each group together while balancing the products. We removed 12 February candidates that belonged to January groups, then sampled 150 February complaints per product. Each group we detected stayed within a single split.

Look for `split.csv` and `split_audit.json` in `experiments/temporal_probe/`. Check the counts against the [reference audit](experiments/temporal_probe/split_audit.json) in your untouched copy. You should see 1,800 training rows, 450 validation rows and 750 test rows. Both training commands check the local CSV against the new audit.

Expected `split_sha256`

```text
0818240480a392a5aeaf2905b1a69406a4ccedb76c8f164ea6997a27eb2f4174
```

## 4. Train and evaluate both models

The TF-IDF run uses the demo dependencies. We fitted the [vectorizer and LinearSVC](scripts/train_validate.py) on January training complaints only. The vectorizer lowercases the text, counts single words and two-word phrases, and applies L2 normalization to the TF-IDF vectors.

```sh
python3 scripts/run_temporal_experiment.py --model linear
```

For DistilBERT, install the extra packages in the same environment. We used Linux with PyTorch 2.10.0 (CPU) and Transformers 4.57.3. Check that these versions are available for your platform.

```sh
python3 -m pip install -r requirements-temporal-transformer.txt
python3 scripts/run_temporal_experiment.py --model distilbert --threads 6
```

By default, the first run needs internet access to download [DistilBERT base uncased](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) at revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. To run offline, add `--encoder-path` followed by the directory containing a trusted copy of the tokenizer, configuration and safetensors weights. With this option, you need to check the revision yourself.

We kept the encoder weights fixed and processed 24 complaints at a time, with a limit of 128 tokens per complaint. We used attention-masked mean pooling so that padding tokens did not affect the average embedding. We then normalized each vector and trained a LinearSVC classifier. The saved transformer pipeline contains the normalizer and classifier. You still need the encoder to process new text.

## 5. Check the results

We calculated the [review margin](scripts/temporal_review.py) by subtracting the second-highest score from the highest. For each model, we chose a cutoff that targeted 80% automatic coverage on January validation. The model accepts a positive margin at or above the cutoff. A tie for first place always goes to review. We set both cutoffs before scoring February.

The [experiment script](scripts/run_temporal_experiment.py) writes three files per run in `experiments/temporal_probe/`.

| Model | Saved files | Review cutoff |
|---|---|---:|
| TF-IDF | `linear_model.joblib`, [linear_summary.json](experiments/temporal_probe/linear_summary.json), `linear_test_predictions.csv` | 0.4471029945784075 |
| DistilBERT | `distilbert_model.joblib`, [distilbert_summary.json](experiments/temporal_probe/distilbert_summary.json), `distilbert_test_predictions.csv` | 0.2917854060927345 |

Compare the split hash, cutoff, macro-F1, accuracy, number accepted and errors among accepted cases with the summaries in your untouched copy. Floating-point values can vary slightly by platform. Training again can also change the model file’s hash, so compare predictions and metrics when checking repeated runs. Keep the per-ID prediction files local.

### Reproduction on macOS

We repeated the DistilBERT experiment on an Apple M1 MacBook with 8 GB of memory using four CPU threads. We reused the verified exclusion subset and rebuilt the temporal split, which produced the same SHA-256 checksum as the original experiment.

```sh
python3 scripts/run_temporal_experiment.py --model distilbert --device cpu --threads 4
```

The validation macro-F1, test macro-F1 and test accuracy remained unchanged at 0.8037, 0.7456 and 74.53%, respectively. Both runs accepted 491 of the 750 test complaints, with 426 correct predictions.

The review threshold changed slightly from 0.291785 to 0.291585. The serialized model also had a different SHA-256 checksum. These differences did not change the reported evaluation metrics. We did not compare individual predictions between the two runs.
