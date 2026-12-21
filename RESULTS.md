# Results

All numbers come from the printed output of `end-to-end-spam-detection.ipynb` on the 20% held-out test split (1,034 messages).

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

![Accuracy and precision by classifier](docs/model_comparison.png)

Naive Bayes and KNN have perfect precision, so they never flag a legitimate message as spam, but they miss more spam. Ensemble tree models and SVC give the best balance of both metrics.

