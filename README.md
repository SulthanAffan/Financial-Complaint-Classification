# Financial Complaint Classification · Group 6

**[Live demo · Open the Financial Complaint Classifier](https://financial-complaint-classifier-group6.streamlit.app/)**

Choose **Try an example** and click **Classify complaint**, or upload [demo_batch.csv](examples/demo_batch.csv) in **Batch CSV** mode and click **Classify CSV**. Use synthetic complaints only. Do not enter personal or financial information.

We trained two classifiers on English complaints received by the Consumer Financial Protection Bureau (CFPB) in January 2025. We tested both models on February complaints. We chose TF-IDF + LinearSVC for the app because it had the higher macro-F1 on the January validation set.

The app suggests a product or flags the complaint for review. The five labels are Checking or savings account, Credit card, Debt collection, Mortgage and Student loan.

## Run the app locally

The trained model comes with the project. You can try the app without downloading the CFPB data or DistilBERT. Only load model files from a source you trust.

We used Python 3.13.15. Run these commands from the project folder on macOS or Linux.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-demo.txt
python3 -m streamlit run app_temporal.py --server.address 127.0.0.1 --server.port 8501
```

In Windows PowerShell, create the environment with `py -3.13 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Then run the last two commands above using `python` instead of `python3`.

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). If that port is busy, change 8501 to 8502 in the command and the URL. Keep the terminal open while you use the app. Press Ctrl+C to stop it.

## Deploy on Streamlit Community Cloud

Select the `main` branch, set the entry point to `app_temporal.py` and choose Python 3.13 in Advanced settings. The root [requirements.txt](requirements.txt) loads the same dependencies as the local demo. The app needs no API keys.

## Try a complaint or a CSV

In **Single Complaint**, enter an English complaint or select one of the three options under *Try an example*. Click *Classify complaint*.

| Example | Expected result |
|---|---|
| Checking or savings account | Processed · Checking or savings account |
| Credit card | Processed · Credit card |
| Needs review | The two highest-scoring categories are Credit card and Debt collection. The app withholds the product label. |

The dropdown contains a selection of examples. You can type complaints about any of the five products. For example, paste this text to try Mortgage.

> My mortgage servicer charged me a late fee even though I paid my monthly mortgage payment on time.

In **Batch CSV**, upload [demo_batch.csv](examples/demo_batch.csv). The app automatically selects `Narrative`. Click *Classify CSV*. The first row uses the example above.

| Row | Status | Product | Reason |
|---|---|---|---|
| 1 | Processed | Mortgage | The top score leads by at least the review threshold. |
| 2 | Needs review | Blank | The two leading scores are too close to choose a product. |
| 3 | Unprocessed | Blank | The complaint is empty. |

For **Needs review**, the app names the two highest-scoring categories for that complaint in the warning or the CSV Reason column. These are candidates for review. A tie for first place also triggers Needs review. The app flags the case without forwarding it to a reviewer.

Unprocessed also covers whitespace-only text, complaints over 30,000 characters and text with no terms in the model’s vocabulary.

For [synthetic_complaints.csv](examples/synthetic_complaints.csv), the app preselects `narrative`. If several text columns are available, check the selection before classifying. The app excludes common ID headers and columns without letters from the selector. It keeps IDs in the results and the downloaded CSV. Keep demo data synthetic. Use UTF-8, unique nonempty column names and the same number of fields in every row. The app accepts 1 to 5,000 data rows and files up to 10,000,000 bytes.

Filter by product or status, then select *Download filtered CSV*. The download, `temporal_predictions.csv`, keeps the original columns for the rows you selected and adds Predicted Product, Status and Reason. If a column name already exists, the app adds a number to the new name.

## What we found

We used the [CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). We split the complaints by the date the CFPB received them. Both models saw the same examples in each split.

| Split | Per product | Total | How we used it |
|---|---:|---:|---|
| January training | 360 | 1,800 | Fit the classifiers |
| January validation | 90 | 450 | Compare models and set each review threshold |
| February test | 150 | 750 | Check performance one month later |

Macro-F1 and overall accuracy include every complaint, even those flagged for review. The last three rows show what happened when we applied the review thresholds in February.

| Metric | Word TF-IDF + LinearSVC | Frozen DistilBERT + LinearSVC |
|---|---:|---:|
| January validation macro-F1 | 0.88808375 | 0.803726998 |
| February test macro-F1 | 0.8928374348 | 0.7455872864 |
| February accuracy | 89.20% | 74.53% |
| Classified automatically | 547/750 (72.93%) | 491/750 (65.47%) |
| Flagged for review | 203 | 259 |
| Correct among automatic predictions | 527/547 (96.34%) | 426/491 (86.76%) |

We set each threshold to target 80% automatic coverage on January validation. Both models fell below that target in February. The app got 527 of its 547 automatic predictions right (96.34%). We did not measure how reviewers would handle the other 203.

Our balanced sample differs from the mix of products in the CFPB archive. One test month tells us little about long-term performance. We cleaned and grouped complaints across both months before the final split, so both months influenced which cases we kept. We may have missed some shared templates. For DistilBERT, we kept the encoder frozen and limited each input to 128 tokens.

## Tests and reproduction

Run the three tests from the project folder with the demo environment active.

```sh
python3 -m unittest discover -s tests -v
```

[The tests](tests/test_temporal_review.py) check the threshold and tie rules, batch statuses and original columns, and an ambiguous complaint with the trained model. Use the CSV example above to check the upload, filters and download.

[app_temporal.py](app_temporal.py) contains the interface. [complaint_demo.py](complaint_demo.py) handles input checks and CSV processing. Local settings, styles and sample files are in `.streamlit/`, `assets/` and `examples/`.

The application header background was generated using OpenAI's image generation tool.

The [reproduction notes](README_temporal.md) explain how to use `scripts/` to rebuild the data and compare your results with the [saved model, split audit and summaries](experiments/temporal_probe/).

We kept the language detection results and manual review decisions so that others can reproduce our language filtering without running Apple NaturalLanguage again. Neither file contains complete complaint narratives. However, complaint IDs can still be linked to records in the public CFPB database. We excluded the original dataset and individual predictions from this repository.
