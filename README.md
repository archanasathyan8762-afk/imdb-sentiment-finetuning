# IMDB Sentiment: Classic ML vs Fine-Tuned DistilBERT
This project compares a classic model (TF-IDF + logistic regression) with a fine-tuned DistilBERT on IMDB movie review sentiment, using the same 9917 review test set. The baseline reaches an accuracy of 0.9046 and F1 score of 0,9062 while DistilBERT reaches 0.9378 and 0.9379 which is about 35.7% fewer errors. That accuracy has a cost DistilBERT is about 268 MB against 0.92 MB and about 363 ms per review on CPU against under 1 ms.

# Results
