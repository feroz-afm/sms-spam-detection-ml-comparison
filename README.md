# SMS Spam Detection: Comparing 11 Classifiers

<p align="center"><img src="docs/banner.png" alt="Project banner" width="420"></p>

This project asks one question: which standard machine learning classifier is best at telling spam SMS messages from normal ones?
Everything runs in one notebook, `end-to-end-spam-detection.ipynb`, which reads the code below in order.

**Result:** Extra Trees scored the highest accuracy (0.978) on the 20% test split. Naive Bayes and KNN had precision of 1.0, meaning they never labelled a normal message as spam, but they missed more spam.

## 1. The data

- File: `spam.csv` from the UCI SMS Spam Collection (Kaggle `uciml/sms-spam-collection-dataset`), read with `encoding='latin1'`.
- The file has 5,572 rows. Three columns named `Unnamed: 2`, `Unnamed: 3` and `Unnamed: 4` are empty or nearly empty, so they are dropped.
- Columns are renamed: `v1` becomes `target` (the label) and `v2` becomes `text` (the message).
- `LabelEncoder` turns the labels into numbers: `ham` = 0, `spam` = 1.
- 403 rows are exact duplicates and are removed (`drop_duplicates`), leaving **5,169 messages**.
- After de-duplication: 87.37% are `ham` (4,516 messages) and 12.63% are `spam` (653 messages).

## 2. Exploratory analysis

The notebook adds three length features per message:

- `num_characters`: `len(text)`
- `num_words`: NLTK word tokens
- `num_sentence`: NLTK sentence tokens

Spam messages are longer. Mean characters are 137.9 for spam versus 70.5 for ham. Mean words are 27.7 versus 17.1. The notebook also draws histograms, a pairplot, a correlation heatmap, and WordClouds and top-30 word bar charts for each class.

## 3. Text cleaning (`transform_text`)

Each message goes through these steps in order:

1. Lowercase.
2. Split into word tokens with `nltk.word_tokenize`.
3. Keep only tokens that are letters or digits (`isalnum`).
4. Remove English stopwords (for example "the", "is") and punctuation.
5. Reduce each word to its stem with the Porter stemmer (for example "winning" becomes "win").

The cleaned text is stored in a new column, `transformed_text`.

## 4. Features (TF-IDF)

`TfidfVectorizer(max_features=3000)` turns each cleaned message into a row of 3,000 numbers. Each number reflects how often a word appears in that message, weighted down for words that appear in many messages.

## 5. Train and test split

`train_test_split(test_size=0.20, random_state=2)` gives **4,135 messages for training and 1,034 for testing**.

## 6. Classifiers

Each classifier is trained on the training split and scored on the test split, using `accuracy_score` and `precision_score`.

| Name in notebook | Model | Settings |
|---|---|---|
| SVC | Support vector classifier | `kernel='sigmoid'`, `gamma=1.0` |
| KNN | K-nearest neighbours | default (k = 5) |
| NB | Multinomial Naive Bayes | default |
| DT | Decision tree | `max_depth=5` |
| LR | Logistic regression | `solver='liblinear'`, `penalty='l1'` |
| RF | Random forest | 50 trees |
| Adaboost | AdaBoost | 50 estimators |
| Bgc | Bagging | 50 estimators |
| ETC | Extra Trees | 50 trees |
| GBDT | Gradient boosting | 50 estimators |
| xgb | XGBoost | 50 estimators |

## 7. Results (printed output of the notebook)

| Model | Accuracy | Precision |
|---|---|---|
| ETC | 0.978 | 0.967 |
| RF | 0.977 | 0.975 |
| SVC | 0.976 | 0.975 |
| NB | 0.971 | 1.000 |
| xgb | 0.971 | 0.950 |
| Bgc | 0.959 | 0.869 |
| LR | 0.956 | 0.970 |
| GBDT | 0.951 | 0.931 |
| DT | 0.929 | 0.828 |
| Adaboost | 0.924 | 0.839 |
| KNN | 0.905 | 1.000 |

Full charts are in [RESULTS.md](RESULTS.md).

## Known problems in the notebook

- **Data leakage:** `fit_transform` runs on all 5,169 messages before the train/test split, so the test set influences the vocabulary and weights the models use.
- **Wrong chart:** the "ham" top-30 word chart is built from `spam_carpos` (spam words), so it shows spam words, not ham words.
- **Summary mismatch:** the notebook's written summary says SVC has the highest accuracy. The printed numbers show ETC (0.978) and RF (0.977) above SVC (0.976).
- **Table mismatch:** the notebook's own markdown table differs from the printed output for some models: DT precision (0.842 vs 0.828), Adaboost precision (0.820 vs 0.839), LR precision (0.96 vs 0.970), RF precision (0.983 vs 0.975), and xgb accuracy (0.968 vs 0.971).
- **Unused code:** `CountVectorizer` is created but never used.
- **Only two metrics:** recall and F1 are not computed, so the notebook does not show how much spam was missed.
- **Title:** the notebook is titled "Email Spam Detection", but the data is SMS messages.

## Run it

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
jupyter notebook end-to-end-spam-detection.ipynb
```

Put `spam.csv` where the data-loading cell expects it.

## Files

| File | Contents |
|---|---|
| `end-to-end-spam-detection.ipynb` | Full notebook |
| [`RESULTS.md`](RESULTS.md) | Metrics and charts |
| [`METHODOLOGY.md`](METHODOLOGY.md) | Steps and settings |
| `requirements.txt` | Packages |

## Author

<p align="center"><img src="docs/author.png" alt="Md Feroz Ahmed" width="220"></p>

**Md Feroz Ahmed**: [GitHub](https://github.com/feroz-afm) · [Kaggle](https://www.kaggle.com/mdferozahmedafm)
