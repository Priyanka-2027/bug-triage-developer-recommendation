# Bug Triaging — Automated Developer Recommendation

A UROP research project that trains and evaluates six models (4 ML + 2 DL) to automatically recommend the most suitable developer for a new bug report, using **only the bug's summary text** as input. The same pipeline is applied to three real-world bug tracker datasets for cross-project comparison.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Pipeline Overview](#pipeline-overview)
- [Models](#models)
- [Evaluation](#evaluation)
- [How to Run](#how-to-run)
- [Key Design Decisions](#key-design-decisions)
- [Output Files](#output-files)
- [Research Integrity Notes](#research-integrity-notes)
- [Dependencies](#dependencies)

---

## Problem Statement

When a bug is filed in a tracker, it must be routed to the right developer — a task called **bug triaging**. Manual triage is slow and error-prone at scale. This project asks: given only the free-text summary of a new bug, can a model rank the most likely historical assignee in its Top-5 or Top-10 suggestions?

The input to every model is the cleaned `Summary` field only. No `Product`, `Component`, or any other metadata column is used. This makes the task purely NLP-based and reflects a realistic scenario where such fields may not yet be filled at the time of filing.

---

## Datasets

| File | Format | Bug Rows | Source |
|---|---|---|---|
| `Apache Dataset.csv` | CSV | 10,000 | Eclipse IDE projects (JDT, PDE, Platform, e4) — Apache Bugzilla |
| `Eclipse Dataset New.csv` | CSV | 20,570 | Eclipse IDE projects — Eclipse Bugzilla |
| `Netbens Dataset.xlsx` | Excel | 10,504 | Mozilla/Firefox bugs — Mozilla Bugzilla |

### Apache Dataset Columns (29)
`Bug ID`, `Product`, `Component`, `Assignee`, `Status`, `Resolution`, `Summary`, `Changed`, `Assignee Real Name`, `Classification`, `Flags`, `Hardware`, `Keywords`, `Number of Comments`, `Opened`, `OS`, `Priority`, `QA Contact`, `QA Contact Real Name`, `Reporter`, `Reporter Real Name`, `Severity`, `Tags`, `Target Milestone`, `URL`, `Version`, `Votes`, `Whiteboard`, `Alias`

### Eclipse Dataset Columns (16)
`Bug ID`, `Product`, `Component`, `Status`, `Summary`, `Changed`, `Assignee Real Name`, `Classification`, `Hardware`, `Opened`, `Number of Comments`, `OS`, `Priority`, `Reporter Real Name`, `Reporter`, `Severity`

### Netbeans Dataset Columns (17)
`Bug ID`, `Summary`, `Updated`, `Assignee Real Name`, `Opened`, `Priority`, `Severity`, `Product`, `Component`, `Version`, `Reporter`, `Keywords`, `Type`, `Hardware`, `OS`, `URL`, `Crash Signature`

> **Note:** Despite the filename, the Netbeans dataset contains Mozilla/Firefox bugs sourced from Mozilla Bugzilla.

---

## Project Structure

```
Final UROP Work/
├── Apache Dataset.csv          # Apache/Eclipse bug reports
├── Apache_code.ipynb           # Analysis notebook for Apache dataset
├── Eclipse Dataset New.csv     # Eclipse bug reports
├── Eclipse_code.ipynb          # Analysis notebook for Eclipse dataset
├── Netbens Dataset.xlsx        # Mozilla/Firefox bug reports
├── Netbens_code.ipynb          # Analysis notebook for Netbeans dataset
├── .gitignore
└── README.md
```

All three notebooks implement the identical pipeline — the same 32-cell structure applied to each dataset independently for cross-project comparison.

---

## Pipeline Overview

### 1. Data Loading
Datasets are loaded via Google Colab's file upload. Only two columns are used as model input and target: `Summary` (input) and `Assignee Real Name` (label).

### 2. Text Cleaning
Each summary is preprocessed as follows:
- Lowercased
- URLs removed
- Punctuation replaced with spaces, but **letters, digits, `.` and `_` are kept** — preserving version numbers, Java package identifiers (e.g. `org.eclipse.jdt`), and technical tokens
- Tokens shorter than 2 characters are dropped
- Stop-words are **kept** for the models (phrases like "does not work" carry routing signal) but excluded from the Most Frequent Terms list

### 3. Developer Filtering
Developers with fewer than `MIN_SAMPLES_PER_DEVELOPER` bugs (default: **20**) are excluded — too few examples make reliable learning and evaluation impossible. An optional `TOP_N_DEVELOPERS` cap keeps only the N most active developers. All exclusions are counted and reported alongside results so scope is always documented.

### 4. Train / Test Split
An 80/20 stratified split by developer is applied. The test set is fully held out — it is never used for fitting vectorizers, vocabularies, dimensionality reduction, or model weights.

### 5. Feature Engineering (ML models)
Three complementary feature groups are built from training summaries only:

| Feature Group | Method | Detail |
|---|---|---|
| Word TF-IDF | `TfidfVectorizer` | Unigrams + bigrams, up to 60,000 features, `sublinear_tf=True` |
| Character TF-IDF | `TfidfVectorizer (char_wb)` | 2–5-gram character n-grams, up to 60,000 features |
| MFT binary features | `CountVectorizer` | 400 most frequent training terms, binary encoding |

The three feature matrices are horizontally concatenated (via `scipy.sparse.hstack`) before being fed to the ML models.

### 6. Hyper-parameter Selection
The regularisation parameter `C` for Logistic Regression and Linear SVM is chosen on a 15% validation split taken from the training data only (never the test set).

---

## Models

### Part A — Machine Learning

| Model | Key Settings |
|---|---|
| **Logistic Regression** | `solver=lbfgs`, `max_iter=300`, C chosen by validation search over `{10, 30}` |
| **Linear SVM** | `LinearSVC`, `max_iter=3000`, C chosen by validation search over `{0.05, 0.1, 0.3, 1.0}` |
| **Multinomial Naive Bayes** | `alpha=0.05` |
| **Random Forest** | 300 trees, `max_features=sqrt`, `min_samples_leaf=1`, `n_jobs=-1` |

### Part B — Deep Learning: LSTM

Implemented in **PyTorch**. Architecture:

```
Embedding(30000, 128) → Dropout(0.2) → LSTM(128) → Linear(128→128) → Dropout(0.35) → Linear(128→n_classes)
```

- Vocabulary of up to 30,000 tokens, built from training summaries only (index 0 = padding, 1 = OOV)
- Maximum sequence length: 50 tokens
- Optimizer: Adam (lr=0.001)
- Early stopping: patience=3 on a validation loss from a 15% training split
- Up to 15 epochs; best model checkpoint restored

### Part C — Deep Learning: Graph Convolutional Network (GCN)

Each bug report is a **graph node**. Edges connect textually similar bugs using cosine nearest-neighbor search over SVD-reduced TF-IDF vectors.

**Graph construction:**
1. Word + character TF-IDF features are reduced to 256 dimensions with `TruncatedSVD`
2. A k-NN graph (k=10) is built using cosine similarity on the reduced features
3. Self-loops are added and the adjacency matrix is symmetrically degree-normalised

**GCN architecture:**
```
GCNLayer(256→256) → ReLU → Dropout(0.35) → GCNLayer(256→n_classes)
```

- Optimizer: Adam (lr=0.01, weight_decay=5e-4)
- Early stopping: patience=7 on validation loss, up to 200 epochs
- Transductive setting: test-node text is visible for building the unlabeled similarity graph, but test labels are never used

---

## Evaluation

### Metrics
All models are evaluated on **Top-5 and Top-10 accuracy** — the fraction of test bugs where the true assignee appears in the model's top-k ranked suggestions.

For each k, the following are also reported:
- **Weighted Precision / Recall / F1** — accounts for class imbalance
- **Macro Precision / Recall / F1** — weights every developer equally, exposing weak performance on minority developers

### How Top-k predictions are made for P/R/F1
For each test bug, if the true developer is in the top-k (a hit), the prediction is recorded as the true label. If not (a miss), the model's rank-1 prediction is used. Standard sklearn metrics are then computed on these predictions.

> Weighted recall always equals Top-k accuracy by construction. Macro-F1 is the more informative diagnostic for uneven developer workloads.

### Confusion Matrices
One figure per model with Top-5 and Top-10 confusion matrices side by side. Axes show numeric developer IDs (mapped to names via `developer_label_mapping.csv`). Saved as PNGs.

---

## How to Run

The notebooks are designed for **Google Colab** (with optional T4 GPU for faster DL training).

1. Open any notebook in [Google Colab](https://colab.research.google.com)
2. Go to **Runtime → Change runtime type → T4 GPU** (optional but recommended for LSTM and GCN)
3. Run all cells in order
4. When prompted by the file upload cell, upload the corresponding dataset:
   - `Apache_code.ipynb` → upload `Apache Dataset.csv`
   - `Eclipse_code.ipynb` → upload `Eclipse Dataset New.csv`
   - `Netbens_code.ipynb` → upload `Netbens Dataset.xlsx`

To scope the task (and raise accuracy legitimately), set in Section 5:
```python
MIN_SAMPLES_PER_DEVELOPER = 20   # exclude developers with fewer bugs
TOP_N_DEVELOPERS = 50            # keep only the 50 most active developers (None = all eligible)
```

### Recommend a developer for a new bug
After training, call the helper from Section 10:
```python
recommend_developer(
    "Null pointer exception when opening project explorer",
    model_name="Logistic Regression",
    top_k=5
)
# Returns: [(1, 'Developer Name'), (2, '...'), ...]
```
Supported `model_name` values: `"Logistic Regression"`, `"Linear SVM"`, `"Naive Bayes"`, `"Random Forest"`.

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Summary-only input | Fields like Product and Component may not be filled at bug submission time; this keeps the approach realistic and focused |
| Top-5 / Top-10 accuracy | A triage tool produces a ranked shortlist, not a single assignment; Top-k reflects actual usage |
| Stop-words kept | Short phrases like "does not work" carry developer-routing signal in bug summaries |
| MFT binary features | Explicit presence/absence of the 400 most common domain terms adds complementary signal to TF-IDF |
| Validation split for C tuning | Keeps hyper-parameter selection entirely within training data |
| GCN transductive setting | Test-node text builds the similarity graph but test labels are never seen during training |
| Developer scope documented | Coverage is always printed; a smaller scope raises accuracy by making the task easier, not by any data leakage |

---

## Output Files

The following files are saved by the notebooks (excluded from git via `.gitignore` as they are reproducible):

| File | Contents |
|---|---|
| `bug_triage_model_comparison.csv` | Top-5 and Top-10 metrics for all 6 models |
| `developer_label_mapping.csv` | Maps numeric class ID → developer name |
| `mft_top_terms.csv` | Top 400 most frequent training terms and their counts |
| `top5_top10_metrics.png` | Bar chart comparing all models on accuracy, precision, recall, F1 |
| `confusion_matrix_<model>.png` | Per-model confusion matrices for Top-5 and Top-10 |

---

## Research Integrity Notes

- The test set is never used for fitting, feature building, or hyper-parameter selection.
- TF-IDF vectorizers, MFT vocabulary, LSTM word index, and GCN SVD are all fitted on training data only.
- The GCN's transductive graph uses test-node text (not labels) for the unlabeled similarity structure — this is standard and documented.
- Developer scope (`MIN_SAMPLES_PER_DEVELOPER`, `TOP_N_DEVELOPERS`) is always printed alongside results so numbers are never quoted without context.
- Accuracy alone can hide weak performance on minority developers — macro-F1 and confusion matrices are included for this reason.
- This system predicts historical assignee patterns. It does not determine who is *objectively* best. A production deployment should present ranked suggestions for human review.

---

## Dependencies

```
numpy
pandas
matplotlib
seaborn
scikit-learn
scipy
torch          # PyTorch
openpyxl       # for reading .xlsx (Netbeans dataset)
```

Install with:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy torch openpyxl
```

GPU support (Colab): select **Runtime → Change runtime type → T4 GPU**. The code detects CUDA automatically and falls back to CPU otherwise.
