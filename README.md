# IMDB Sentiment: Classic ML vs Fine-Tuned DistilBERT

This project compares a classic model (TF-IDF + logistic regression) with a fine-tuned DistilBERT on IMDB movie review sentiment, using the same 9917 review test set.
The baseline reaches an accuracy of 0.9046 and F1 score of 0.9062 while DistilBERT reaches 0.9378 and 0.9379 which is about 35% fewer errors. 
That accuracy has a cost DistilBERT is about 268 MB against 0.92 MB and about 363 ms per review on CPU against under 1 ms.

## Results

| Model | Accuracy | F1 Score | Model Size | Speed on CPU(per review) |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.9046 | 0.9062 | ~0.92 MB | under 1 ms |
| Fine-tuned DistilBERT | 0.9378 | 0.9379 | ~268 MB | ~363 ms |

DistilBERT made about 35.7% fewer mistakes(946 errors down to about 617 on the test set).

**How the speed was measured:** the DistilBERT figure(~363 ms per review)comes from a sample of 200 reviews,while the baseline figure(under 1 ms) comes from the full 9,917-review set.

## The Trade-off

- **Accuracy:** DistilBERT wins. It reads each word in the context of the words around it. In a small five sentence test it still misclassified 'not bad' and 'isn't bad', so it is better on average, not reliable on negation
- **Size:** TF-IDF is about 290X smaller.
- **Speed:** TF-IDF is practically instant,while Distilbert takes a few hundred ms per review on a CPU.

**Takeaway:** the better model is not always the right model. For a small app on a cheap server, TF-IDF is a strong, fast choice. When every mistake is costly and you have the compute, DistilBERT is worth it.

## The two models

**1. Baseline: TF-IDF + Logistic Regression**
TF-IDF turns each review into numbers based on how important its words are. Logistic regression then uses those numbers to decide positive or negative. It counts words but does not understand sentence meaning.
 
**2. DistilBERT (fine-tuned)**
DistilBERT is a smaller, faster version of the BERT language model. It was fine-tuned on the IMDB reviews on Kaggle (GPU) for 2 epochs with a maximum review length of 512 tokens.

## Setup and How to Run

### 1.What is not in this Repo

- **The Dataset.** Download **"IMDB Dataset of 50k movie reviews"** from kaggle and save the csv here:

```
data/IMDB Dataset.csv
```

- **The trained DistilBERT model.** the model was trained with the notebook in `notebooks/` (run on kaggle with GPU). The scripts `speed_check.py` and `load_check.py` expect the trained model in this folder:

```
models/distilbert-imdb-final
```

### 2. Install

```bash
# create  virtual environment
python -m venv venv

# activate it
# Windows:
venv\Scripts\activate
# Mac / Linux:
source venv/bin/activate

# install the libraries
pip install -r requirements.txt
```

### 3. Run order

1. **Prepare the data:** `src\data_loader.py` cleans the reviews,removes duplicates and splits them into train and test sets.Used by the other scripts
2. **Train and evaluate baseline:** `tfidf_baseline.py` provides the accuracy f1 score
3. **train DistilBERT:** open the `notebooks/` on kaggle and run it with a GPU.
4. **check the model loads:** `python load_check.py`
5. **Measure Speed:** `python speed_check.py`

## Tech used

Python, scikit-learn, Hugging Face Transformers, pytorch, kaggle(GPU)

## Limitations

- The reviews are cut at 512 tokens, and about 13% of test reviews are longer.
- Both models misjudge "not bad", and the training data labels 64% of reviews containing it as negative.
- The negation test used five sentences, so it shows a weakness but doesn't measure how often it happens.

## What i learned

- Understood about the negations affecting the accuracy and discovering duplicates,HTML tags in the data.
- How to fine-tune a pre-trained transformer on a custom dataset
- About the model size and speed which adds on to the accuracy in real projects

## Author

Archana Kishna
BCA Student
