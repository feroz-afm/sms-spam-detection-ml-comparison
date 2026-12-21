# SMS Spam Detection: Comparing 11 Classifiers

<p align="center"><img src="docs/banner.png" alt="Project banner" width="420"></p>

An end-to-end SMS spam detection pipeline. Messages are cleaned, stemmed and turned into TF-IDF features, then 11 scikit-learn and XGBoost classifiers are compared on accuracy and precision.

**Best result:** Extra Trees (ETC) reached **97.8% accuracy** on a held-out 20% split, with Random Forest (97.7%) and SVC (97.6%) close behind.

