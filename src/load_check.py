import torch
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
tokenizer=AutoTokenizer.from_pretrained("models/distilbert-imdb-final")
my_model=AutoModelForSequenceClassification.from_pretrained("models/distilbert-imdb-final")
print(sum(p.numel()for p in my_model.parameters()))

test_reviews = [
    "This movie is bad.",
    "This movie isn't bad.",
    "This movie is not good",
    "This movie is not bad.",
    "This movie is absolutely terrible.",
    "This movie is excellent."
]
encode=tokenizer(test_reviews,truncation=True,max_length=512,padding=True,return_tensors="pt")
with torch.no_grad():
    out = my_model(**encode).logits
logits=out
pred=logits.argmax(dim=-1)
for sentence,p,scores in zip(test_reviews,pred,logits):
    print(p.item())
    print(scores.tolist())