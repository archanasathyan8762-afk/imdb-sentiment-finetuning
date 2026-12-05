from data_loader import load_splits
import torch
import time
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
tokeniser=AutoTokenizer.from_pretrained("models/distilbert-imdb-final")
my_model=AutoModelForSequenceClassification.from_pretrained("models/distilbert-imdb-final")
train_df,test_df=load_splits()
fixed=test_df.sample(200,random_state=42)["review"].tolist()
print(len(fixed))
batch=fixed[0:8]
encode=tokeniser(batch,truncation=True,max_length=512,padding=True,return_tensors="pt")
with torch.no_grad():
    out=my_model(**encode)
print(out.logits.shape)
start=time.perf_counter()
for i in range(0,200,8):
    batch=fixed[0:8]
    encode=tokeniser(batch,truncation=True,max_length=512,padding=True,return_tensors="pt")
    with torch.no_grad():
        out=my_model(**encode)
end=time.perf_counter()
print("ms per review:",(end-start)/200*1000)