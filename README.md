# Financial Complaint Classification

Natural Language Processing final project, Group 6

[Streamlit demo](https://financial-complaint-classifier-group6.streamlit.app/)

We built a web application with Streamlit to identify which financial product a complaint is about. For example, “My mortgage servicer charged me a late fee” points to a mortgage. “I was charged a fee after making a payment” could describe several products. When the two highest scores are too close, the website leaves the product blank and flags the complaint for review.

### Using the website

Use synthetic examples only. Do not enter personal or financial information.

- **Single Complaint** — Type a complaint in English or choose an example, then click **Classify complaint**. Try the **Needs review** example to see which two categories scored highest.
- **Batch CSV** — Upload [demo_batch.csv](examples/demo_batch.csv) and click **Classify CSV**. The website uses the Narrative column and keeps the IDs in the output. You can filter by product or status and download the selected rows.

The demo CSV has three rows. The first gets a Mortgage label, the second needs review, and the third is empty, so it appears as Unprocessed. The website flags uncertain cases for a person to check. It does not send them to a reviewer.

### Dataset and models

We sampled 3,000 English complaints from the [CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), with 600 each for checking or savings accounts, credit cards, debt collection, mortgages and student loans.

We trained on 1,800 complaints from January 2025 and used another 450 from January for validation. We held out 750 February complaints to see how well the models handled a later month.

Both models used LinearSVC. TF-IDF used words and word pairs from the full complaint. Frozen DistilBERT used the first 128 tokens and averaged their vectors, excluding padding. We chose TF-IDF for the website because it had the higher macro-F1 score on the January validation set.

### Results

| Metric | TF-IDF + LinearSVC | Frozen DistilBERT + LinearSVC |
| --- | ---: | ---: |
| January validation macro-F1 | 0.8881 | 0.8037 |
| February test macro-F1 | 0.8928 | 0.7456 |
| February accuracy (all 750 cases) | 89.20% | 74.53% |
| Automatic labels | 547 (72.93%) | 491 (65.47%) |
| Flagged for review | 203 | 259 |
| Accuracy on automatic labels | 96.34% | 86.76% |

For each model, we set a cutoff on the gap between the two highest scores so that 80% of January validation cases received an automatic label. In February, both models fell below that coverage target.

TF-IDF flagged 61 of its 81 errors, along with 142 predictions that would have been correct. We did not measure reviewer accuracy or time. The test covers one month with equal class sizes, so results may differ with actual complaint volumes. We also grouped similar complaints across both months before splitting the data, which influenced which cases we kept.

### Local setup (Windows)

The repository includes the trained TF-IDF model. You can run the website without downloading the CFPB dataset or DistilBERT.

Extract the project ZIP or clone the repository. Open **Command Prompt or PowerShell** in the folder containing `app_temporal.py` and `requirements-demo.txt`.

**1. Check for Python 3.13**

```powershell
py --list
```

If Python 3.13 is missing or Windows does not recognize `py`, install Python 3.13 with the Python launcher, then reopen the terminal.

**2. Create the virtual environment and install dependencies**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
```

These commands use the virtual environment directly. You can skip manual activation.

**3. Start the website**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_temporal.py --server.address 127.0.0.1 --server.port 8501
```

If Streamlit asks for an email address, leave it blank and press Enter. Open `http://127.0.0.1:8501` in your browser. The website is running on your computer, so you can ignore the **Deploy** button.

Keep the terminal open while using the website. Press Ctrl+C to stop it. To run it again, repeat step 3 from the project folder.

### Tests and data notes

To run the tests, open another terminal in the same folder.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

See `README_temporal.md` for instructions to reproduce the experiments. Saved results are in `experiments/temporal_probe/`.

We excluded raw complaint narratives and individual predictions. The language detection and review files contain complaint IDs that can be linked to public CFPB records.

### Streamlit Community Cloud

For cloud deployment, select the `main` branch, set `app_temporal.py` as the entry point and choose Python 3.13. The root `requirements.txt` loads the demo dependencies.
