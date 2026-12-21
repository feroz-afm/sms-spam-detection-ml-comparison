# SMS Spam Detection: Comparing 11 Classifiers

<p align="center"><img src="docs/banner.png" alt="Project banner" width="420"></p>

An end-to-end SMS spam detection pipeline. Messages are cleaned, stemmed and turned into TF-IDF features, then 11 scikit-learn and XGBoost classifiers are compared on accuracy and precision.

**Best result:** Extra Trees (ETC) reached **97.8% accuracy** on a held-out 20% split, with Random Forest (97.7%) and SVC (97.6%) close behind.

## Results

Extra Trees is the most accurate model (97.8%). Naive Bayes and KNN have perfect precision. See [RESULTS.md](RESULTS.md) for the full table and charts, and [METHODOLOGY.md](METHODOLOGY.md) for the pipeline.

## Dataset

- **UCI SMS Spam Collection** (Kaggle: `uciml/sms-spam-collection-dataset`, file `spam.csv`).
- 5,572 raw messages. Three empty `Unnamed` columns are dropped, and 403 duplicate rows are removed, leaving **5,169 messages**.
- Labels: `ham` (not spam) is 87.4%, `spam` is 12.6%. The data is imbalanced, so accuracy alone is not a full picture.

![Class distribution](docs/class_distribution.png)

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

<p align="center"><img src="docs/author.png" alt="Md Feroz Ahmed" width="220"></p>

**Md Feroz Ahmed** · [GitHub](https://github.com/feroz-afm) · [Kaggle](https://www.kaggle.com/mdferozahmedafm)
