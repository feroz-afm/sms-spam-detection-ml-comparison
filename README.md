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

![Accuracy and precision by classifier](docs/model_comparison.png)

Naive Bayes and KNN have perfect precision, so they never flag a legitimate message as spam, but they miss more spam. Ensemble tree models and SVC give the best balance of both metrics.

## Dataset

- **UCI SMS Spam Collection** (Kaggle: `uciml/sms-spam-collection-dataset`, file `spam.csv`).
- 5,572 raw messages. Three empty `Unnamed` columns are dropped, and 403 duplicate rows are removed, leaving **5,169 messages**.
- Labels: `ham` (not spam) is 87.4%, `spam` is 12.6%. The data is imbalanced, so accuracy alone is not a full picture.

![Class distribution](docs/class_distribution.png)

## Methodology

1. **Data checks:** load with `latin1` encoding, drop empty columns, rename to `target` and `text`, encode labels with `LabelEncoder`, check for missing values and duplicates.
2. **EDA:** label distribution, message length in characters, words and sentences, histograms, pairplot and correlation heatmap, WordClouds and top-30 word counts for each class.
3. **Text preprocessing:** lowercase, NLTK tokenisation, keep alphanumeric tokens, remove English stopwords and punctuation, Porter stemming.
4. **Features:** TF-IDF with `max_features=3000`.
5. **Split:** 80% train / 20% test with `random_state=2`.
6. **Models:** train and score each classifier on accuracy and precision.

## Model architecture

```
raw SMS text
   │  lowercase → NLTK tokenise → keep alphanumeric → remove stopwords & punctuation → Porter stem
   ▼
TF-IDF vectoriser (max_features = 3000)
   │
   ▼
one classifier (binary: 0 = ham, 1 = spam)
   ├── SVC (sigmoid kernel, gamma = 1.0)
   ├── KNN (default k = 5)
   ├── Multinomial Naive Bayes
   ├── Decision Tree (max_depth = 5)
   ├── Logistic Regression (liblinear, L1)
   ├── Random Forest (50 trees)
   ├── AdaBoost (50 estimators)
   ├── Bagging (50 estimators)
   ├── Extra Trees (50 trees)
   ├── Gradient Boosting (50 estimators)
   └── XGBoost (50 estimators)
```

## Quick start

```bash
pip install numpy pandas matplotlib seaborn wordcloud nltk scikit-learn xgboost
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
jupyter notebook end-to-end-spam-detection.ipynb
```

Download `spam.csv` from Kaggle and update the path in the data-loading cell if needed.

## Limitations

- **Preprocessing leakage:** TF-IDF is fitted on all messages before the train/test split, so test-set vocabulary and IDF weights influence training. Fitting the vectoriser on the training split only would give a more honest estimate.
- **One split, no cross-validation:** each score comes from a single random split.
- **Only accuracy and precision are reported.** Recall, F1 and a confusion matrix would show how many spam messages each model misses.
- **Imbalanced classes** are not handled with class weights or resampling.
- **Dataset name:** the notebook is titled "Email Spam Detection", but the data is SMS messages.
- **Chart bug:** the ham word-count chart reuses the spam word list (`spam_carpos`), so it shows spam words.
- **Summary text vs. output:** the notebook's written summary says SVC has the highest accuracy. The printed results show ETC (0.978) and RF (0.977) above SVC (0.976). The table above uses the printed numbers.

## Future work

- Fit the TF-IDF vectoriser on the training split only, and rerun all models.
- Use stratified k-fold cross-validation and report mean ± standard deviation.
- Report recall, F1 and a confusion matrix for each model.
- Handle the 87/13 imbalance with class weights, and tune the decision threshold.
- Fix the ham word-count chart so it uses the ham word list.
- Test on email data (for example the Enron or SpamAssassin files listed in the notebook) to match the title.
- Compare against a transformer model such as DistilBERT.
- Wrap the best model in a small app that scores a pasted message.

## Author

<p align="center"><img src="docs/author.png" alt="Md Feroz Ahmed" width="120"></p>

**Md Feroz Ahmed** · [GitHub](https://github.com/feroz-afm) · [Kaggle](https://www.kaggle.com/mdferozahmedafm)
