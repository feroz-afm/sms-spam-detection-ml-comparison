# SMS Spam Detection: Comparing 11 Classifiers

<p align="center"><img src="docs/banner.png" alt="Project banner" width="420"></p>

An end-to-end SMS spam detection pipeline. Messages are cleaned, stemmed and turned into TF-IDF features, then 11 scikit-learn and XGBoost classifiers are compared on accuracy and precision.

**Best result:** Extra Trees (ETC) reached **97.8% accuracy** on a held-out 20% split, with Random Forest (97.7%) and SVC (97.6%) close behind.

## Results

Metrics on the 20% test split (1,034 messages), from the notebook's printed output:

| Model | Accuracy | Precision |
|---|---|---|
| Extra Trees (ETC) | 0.978 | 0.967 |
| Random Forest (RF) | 0.977 | 0.975 |
| SVC (sigmoid kernel) | 0.976 | 0.975 |
| Naive Bayes (NB) | 0.971 | 1.000 |
| XGBoost | 0.971 | 0.950 |
| Bagging | 0.959 | 0.869 |
| Logistic Regression (L1) | 0.956 | 0.970 |
| GBDT | 0.951 | 0.931 |
| Decision Tree (depth 5) | 0.929 | 0.828 |
| AdaBoost | 0.924 | 0.839 |
| KNN | 0.905 | 1.000 |

Naive Bayes and KNN have perfect precision, so they never flag a legitimate message as spam, but they miss more spam. Ensemble tree models and SVC give the best balance of both metrics.

## Dataset

- **UCI SMS Spam Collection** (Kaggle: `uciml/sms-spam-collection-dataset`, file `spam.csv`).
- 5,572 raw messages. Three empty `Unnamed` columns are dropped, and 403 duplicate rows are removed, leaving **5,169 messages**.
- Labels: `ham` (not spam) is 87.4%, `spam` is 12.6%. The data is imbalanced, so accuracy alone is not a full picture.

