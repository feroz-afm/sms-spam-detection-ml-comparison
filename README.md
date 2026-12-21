# SMS Spam Detection: Comparing 11 Classifiers

<p align="center"><img src="docs/banner.png" alt="Project banner" width="420"></p>

This project answers one practical question: **which standard machine learning classifier is best at telling spam SMS messages from normal ones?**

Everything is in one notebook, `end-to-end-spam-detection.ipynb`. It goes from loading the raw file to scoring 11 classifiers. This README explains each step the notebook takes, what the code does, and what the numbers mean.

**Headline result:** Extra Trees had the highest accuracy, **0.978** (97.8% of test messages labelled correctly). Naive Bayes and KNN had a precision of **1.0**, which means they never labelled a normal message as spam, but they missed more spam than the top models.

---

## Key terms

| Term | Plain meaning |
|---|---|
| **ham** (label 0) | A normal, wanted message |
| **spam** (label 1) | An unwanted message |
| **Accuracy** | Out of all test messages, the share labelled correctly (spam or ham) |
| **Precision** | Out of all messages the model called spam, the share that really were spam. A precision of 1.0 means no false alarms |
| **Train / test split** | Part of the data is used to teach the model (train); the rest is hidden and used to check it (test) |
| **Classifier** | An algorithm that learns from labelled examples and then labels new messages |

---

## Step 1: Load and clean the data

**Source:** the UCI SMS Spam Collection, distributed on Kaggle as `uciml/sms-spam-collection-dataset` (file `spam.csv`).

What the notebook does:

1. **Reads the file** with `pd.read_csv(..., encoding='latin1')`. The file is not plain UTF-8, so `latin1` is needed to read it without errors.
2. **Drops three empty columns** (`Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`). They come from the file format and contain almost no data.
3. **Renames the columns.** `v1` becomes `target` (the label) and `v2` becomes `text` (the message).
4. **Encodes the labels.** `LabelEncoder` turns the text labels into numbers: `ham` = 0, `spam` = 1.
5. **Checks for missing values.** There are none.
6. **Removes duplicates.** 403 rows are exact copies of earlier rows. `drop_duplicates(keep='first')` keeps one copy of each.

Result: **5,169 messages**. Of these, **4,516 (87.37%) are ham** and **653 (12.63%) are spam**.

That imbalance matters. A model that labelled every message as ham would already be about 87% accurate, so accuracy alone does not show how well spam is being caught.

---

## Step 2: Explore the data

The notebook adds three numeric features to every message:

| Feature | How it is calculated |
|---|---|
| `num_characters` | `len(text)` |
| `num_words` | number of word tokens from `nltk.word_tokenize` |
| `num_sentence` | number of sentences from `nltk.sent_tokenize` |

Spam messages are much longer:

| | Mean characters | Mean words | Mean sentences |
|---|---|---|---|
| Ham | 70.5 | 17.1 | 1.8 |
| Spam | 137.9 | 27.7 | 3.0 |

The correlation between `target` and `num_characters` is 0.385, the strongest link among these features.

The notebook also shows:
- A histogram of length for each class.
- A pairplot of the numeric features, coloured by class.
- A correlation heatmap.
- A WordCloud of the most common words in spam, and one for ham.
- Bar charts of the top 30 words in each class.

These charts are for understanding the data. They do not change the model.

---

## Step 3: Clean the text (`transform_text`)

Raw messages contain capitals, punctuation, and words that carry little meaning ("the", "is", "to"). `transform_text` standardises each message in five steps:

```python
text = text.lower()                      # 1. lowercase: "FREE" and "free" become the same word
text = nltk.word_tokenize(text)          # 2. split into word tokens
# 3. keep only letters and digits
# 4. drop English stopwords and punctuation
# 5. Porter-stem each remaining word
return " ".join(y)                       # join back into one string
```

Worked example, from the notebook:

| Step | Result |
|---|---|
| Original | `Go until jurong point, crazy.. Available only in bugis n great world la e buffet...` |
| Cleaned | `go jurong point crazi avail bugi n great world la e buffet cine got amor wat` |

Notice "crazy" became "crazi" and "available" became "avail". That is the Porter stemmer cutting each word to a root. Stemming lets "winner", "winning" and "won" share one feature, so the model learns from all of them together.

The cleaned text is stored in a new column, `transformed_text`.

---

## Step 4: Turn text into numbers (TF-IDF)

Machine learning models need numbers, not words. The notebook uses **TF-IDF** (term frequency–inverse document frequency):

```python
tfid = TfidfVectorizer(max_features=3000)
X = tfid.fit_transform(df['transformed_text']).toarray()
```

- **Term frequency (TF):** how often a word appears in this message. A word used three times in one message gets a higher score there.
- **Inverse document frequency (IDF):** words that appear in almost every message (such as "call" in SMS) get a lower weight, because they do not tell spam from ham well. Rare words that show up mainly in one class get a higher weight.
- **`max_features=3000`:** the vectoriser keeps only the 3,000 most frequent words across all messages. Each message becomes one row of 3,000 numbers.

The result is a table with 5,169 rows and 3,000 columns, stored in `X`. The labels are in `y`.

---

## Step 5: Split into train and test

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=2)
```

- **Training set:** 4,135 messages (80%). The classifiers learn from these.
- **Test set:** 1,034 messages (20%). These are hidden during training and used only for scoring.
- **`random_state=2`:** fixes the random shuffle, so anyone running the notebook gets the same split.

The split is random and not stratified, so the share of spam in the test set is not forced to match the full data.

---

## Step 6: Train and score 11 classifiers

The notebook creates 11 classifiers and runs the same function on each one:

```python
def train_classifier(clfs, X_train, y_train, X_test, y_test):
    clfs.fit(X_train, y_train)           # learn from the training messages
    y_pred = clfs.predict(X_test)        # label the test messages
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)   # spam is the positive class (1)
    return accuracy, precision
```

| Name in notebook | Model | Settings used |
|---|---|---|
| SVC | Support vector classifier | `kernel='sigmoid'`, `gamma=1.0` |
| KNN | K-nearest neighbours | default (looks at 5 nearest messages) |
| NB | Multinomial Naive Bayes | default |
| DT | Decision tree | `max_depth=5` |
| LR | Logistic regression | `solver='liblinear'`, `penalty='l1'` |
| RF | Random forest | 50 trees |
| Adaboost | AdaBoost | 50 estimators |
| Bgc | Bagging | 50 estimators |
| ETC | Extra Trees | 50 trees |
| GBDT | Gradient boosting | 50 estimators |
| xgb | XGBoost | 50 estimators |

Ensemble models (RF, AdaBoost, Bagging, ETC, GBDT, XGBoost) combine many simple models. Each simple model makes its own prediction, and the ensemble combines them. That is why they often do better than a single decision tree.

---

## Step 7: Results

These numbers come from the notebook's printed output, on the 1,034-message test set.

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

How to read it:
- **Top accuracy** (ETC, RF, SVC) and high precision (above 0.97) together make these the most useful models for this data.
- **NB** and **KNN** have perfect precision but lower accuracy, so they are safe from false alarms but miss more spam.
- **DT** and **Adaboost** are the weakest, with precision below 0.85 and more normal messages wrongly flagged.

Charts and the full discussion are in [RESULTS.md](RESULTS.md). The pipeline is described in [METHODOLOGY.md](METHODOLOGY.md).

---

## Known problems in the notebook

These were found by reading the code and comparing it to the printed output. They are listed so nobody mistakes the results for more than they are.

1. **Data leakage.** `fit_transform` is run on all 5,169 messages before the train/test split. The vocabulary and TF-IDF weights therefore see the test messages, which can make the scores slightly optimistic.
2. **Wrong chart.** The "ham" top-30 word chart is built from `spam_carpos`, which holds spam words. It shows spam words, not ham words.
3. **Summary mismatch.** The notebook's written summary says SVC has the highest accuracy. The printed numbers show ETC (0.978) and RF (0.977) above SVC (0.976).
4. **Table mismatch.** The notebook's own markdown table differs from its printed output for some models: DT precision (0.842 vs 0.828), Adaboost precision (0.820 vs 0.839), LR precision (0.96 vs 0.970), RF precision (0.983 vs 0.975), and xgb accuracy (0.968 vs 0.971).
5. **Unused code.** `CountVectorizer` is created but never used.
6. **Missing metrics.** Recall and F1 are not calculated. Recall would show how much spam was missed, which is the most important question for a spam filter.
7. **Single split.** Each score comes from one random split with one seed.
8. **Title.** The notebook says "Email Spam Detection", but the data is SMS messages.

---

## Run it yourself

1. Download `spam.csv` from Kaggle (`uciml/sms-spam-collection-dataset`) and put it where the data-loading cell expects it.
2. Install the packages and the NLTK data:

   ```bash
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
   ```

3. Open the notebook:

   ```bash
   jupyter notebook end-to-end-spam-detection.ipynb
   ```

Run the cells from top to bottom. The notebook was written in this order, and later cells depend on variables created in earlier ones.

---

## Files

| File | Contents |
|---|---|
| `end-to-end-spam-detection.ipynb` | The full notebook |
| [`RESULTS.md`](RESULTS.md) | Full metrics and charts |
| [`METHODOLOGY.md`](METHODOLOGY.md) | Steps and settings in more detail |
| `requirements.txt` | Python packages |
| `docs/` | Images used in this README and the results |

---

## What could come next

- Fit the vectoriser on the training messages only, then rerun all 11 models.
- Use stratified k-fold cross-validation, so each score is an average over several splits.
- Report recall, F1 and a confusion matrix for every model.
- Handle the 87/13 class imbalance with class weights, and tune the spam threshold.
- Fix the ham word chart so it uses the ham word list.
- Test on email data to match the title.
- Compare against a transformer model such as DistilBERT.

---

## Author

<p align="center"><img src="docs/author.png" alt="Md Feroz Ahmed" width="220"></p>

**Md Feroz Ahmed**: [GitHub](https://github.com/feroz-afm) · [Kaggle](https://www.kaggle.com/mdferozahmedafm)
