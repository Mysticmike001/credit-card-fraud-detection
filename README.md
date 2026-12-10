# Detecting Credit Card Fraud Through Transaction Patterns

**CSC 6740 — Data Mining**  
Toluwani Akintola

This project compares two supervised classifiers and an anomaly detector on a credit card transaction dataset where fraud is rare. The [original notebook](Credit_Card_Fraud_Detection.ipynb) contains the experiments, plots, confusion matrices, and saved results.

## Dataset and methodology

The [original Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 transactions, including 492 labeled as fraud. The notebook found no missing values and removed 1,081 exact duplicate rows, leaving 283,726 transactions, of which 473 (0.167%) were fraudulent. Without transaction IDs, some exact duplicates could represent separate transactions.

Exploratory analysis covered class imbalance, transaction amounts, fraud rates by elapsed hour, and Pearson correlations with the fraud label. Models used the 30 original predictors (elapsed time, amount, and anonymized features V1–V28). A stratified 80/20 split with random seed 42 reserved 56,746 transactions, including 95 fraud cases, for holdout testing.

| Model | Training setup |
| --- | --- |
| Logistic Regression | Standardized predictors, balanced class weights, and a maximum of 1,000 iterations |
| Random Forest | 100 trees, balanced class weights, and unscaled predictors |
| Isolation Forest | 100 trees, contamination set to 0.002, and training on standardized legitimate transactions only |

## Stratified five-fold cross-validation

The notebook used shuffled stratified five-fold cross-validation on the 80% training split, with random seed 42. For Logistic Regression and Isolation Forest, the scaler was fitted separately on each fold's training partition and then applied to that fold's validation partition. Each entry shows the saved mean ± sample standard deviation across the five folds. Precision, recall, and F1 use fraud as the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9758 ± 0.0031 | 0.0605 ± 0.0079 | 0.9179 ± 0.0274 | 0.1135 ± 0.0139 |
| Random Forest | 0.9995 ± 0.0001 | 0.9457 ± 0.0256 | 0.7539 ± 0.0863 | 0.8361 ± 0.0499 |
| Isolation Forest | 0.9968 ± 0.0001 | 0.1762 ± 0.0234 | 0.2542 ± 0.0428 | 0.2080 ± 0.0302 |

Random Forest had the highest F1-score in all five folds and achieved a holdout F1-score of 0.8171, detecting 67 of 95 fraud cases with two false positives. Logistic Regression had the highest mean cross-validation recall (0.9179), with mean precision of 0.0605. Isolation Forest detected about a quarter of fraud cases on average in cross-validation. The short observation period, anonymized predictors, and absence of external validation limit what these results say about performance on other transaction data.

## Run the notebook

1. Download [`creditcard.csv`](https://github.com/Mysticmike001/credit-card-fraud-detection/releases/download/dataset-v1/creditcard.csv) directly from this project’s GitHub release and place it in the same directory as the notebook.
2. In a Python environment, install the dependencies and start JupyterLab.

   ```bash
   python -m pip install -r requirements.txt
   python -m jupyterlab
   ```

3. Open `Credit_Card_Fraud_Detection.ipynb` to view the saved results or run the cells in order.
