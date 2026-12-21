# SMS Spam Detection

<p align="center"><img src="docs/banner.png" alt="Project banner" width="420"></p>

Can a computer tell whether a text message is spam? This project trains 11 common machine learning methods on the same set of SMS messages and compares which one works best.

**Short answer:** Extra Trees was the most accurate. It correctly labelled **97.8%** of test messages. Naive Bayes and KNN never flagged a normal message as spam, but they missed more spam.

## The two labels

- **ham**: a normal message (label 0)
- **spam**: an unwanted message (label 1)

## How it works

1. **Clean the text.** Lowercase it, remove common words such as "the" and "is", remove punctuation, and reduce each word to its root (for example "winning" becomes "win").
2. **Turn text into numbers.** Each message becomes a list of numbers that shows how important each word is (TF-IDF).
3. **Train and test.** 80% of the messages train each model, and the other 20% test it.
4. **Compare.** Every model is scored on accuracy and precision.

## Two terms to know

- **Accuracy:** the share of all messages that were labelled correctly.
- **Precision:** of the messages marked as spam, the share that really were spam. A precision of 1.0 means no normal message was wrongly flagged.

## Results at a glance

| Model | Accuracy | Precision |
|---|---|---|
| Extra Trees | 97.8% | 96.7% |
| Random Forest | 97.7% | 97.5% |
| SVC | 97.6% | 97.5% |
| Naive Bayes | 97.1% | 100% |

The full table for all 11 models and the charts are in [RESULTS.md](RESULTS.md). The steps and model settings are in [METHODOLOGY.md](METHODOLOGY.md).

## The data

- **UCI SMS Spam Collection** from Kaggle.
- It had 5,572 messages. After removing empty columns and 403 duplicates, **5,169 messages** remain.
- About **87%** are normal messages and **13%** are spam. This imbalance is why accuracy alone does not tell the whole story.

## Run it yourself

1. Download `spam.csv` from Kaggle (`uciml/sms-spam-collection-dataset`) and place it where the notebook expects it.
2. Install the packages:

   ```bash
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
   ```

3. Open the notebook:

   ```bash
   jupyter notebook end-to-end-spam-detection.ipynb
   ```

## Files

| File | What it contains |
|---|---|
| `end-to-end-spam-detection.ipynb` | The full notebook: data checks, charts, cleaning, training and scoring |
| [`RESULTS.md`](RESULTS.md) | Every model's accuracy and precision, with charts |
| [`METHODOLOGY.md`](METHODOLOGY.md) | The cleaning steps, features, split, and the settings of each model |
| `requirements.txt` | Python packages needed to run the notebook |

## Limitations

- The results come from one random split, so a different split could give slightly different numbers.
- Only accuracy and precision are reported. Recall (how much spam was caught) and F1 are not.
- The data is imbalanced, and the notebook does not correct for that.
- The vectoriser is fitted on all messages before the split, which may make the scores a little optimistic. See [METHODOLOGY.md](METHODOLOGY.md).
- The notebook's title says "Email", but the data is SMS messages.
- Two problems in the notebook itself: the ham word chart shows spam words, and its written summary names SVC as the most accurate model when the printed numbers show ETC is higher.

## Future work

- Fit the vectoriser only on the training messages, then rerun everything.
- Use cross-validation so each score comes from several splits.
- Report recall, F1 and a confusion matrix.
- Handle the spam/normal imbalance and tune the spam threshold.
- Test on email data to match the title.
- Compare against a transformer model such as DistilBERT.

## Author

<p align="center"><img src="docs/author.png" alt="Md Feroz Ahmed" width="220"></p>

**Md Feroz Ahmed**: [GitHub](https://github.com/feroz-afm) · [Kaggle](https://www.kaggle.com/mdferozahmedafm)
