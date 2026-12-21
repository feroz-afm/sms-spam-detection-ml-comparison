# Methodology

The full pipeline is in `end-to-end-spam-detection.ipynb`.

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
