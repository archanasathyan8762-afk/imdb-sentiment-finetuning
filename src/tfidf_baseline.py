from data_loader import load_splits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score
import time
import joblib
from pathlib import Path
import json

train_df,test_df=load_splits()
tfidf=TfidfVectorizer(max_features=20000,ngram_range=(1,2))
start_time=time.perf_counter()
train_df_vec=tfidf.fit_transform(train_df["review"])
end_time=time.perf_counter()
elapsed_time=end_time-start_time
print("time_fit_transform",elapsed_time)
start_time=time.perf_counter()
test_df_vec=tfidf.transform(test_df["review"])
end_time=time.perf_counter()
elapsed_time_t=end_time-start_time
print("time_transform",elapsed_time_t)
print(train_df_vec.shape)
print(test_df_vec.shape)

model=LogisticRegression(max_iter=1000)
start_time=time.perf_counter()
model.fit(train_df_vec,train_df["label"])
end_time=time.perf_counter()
elapsed_time_fit=end_time-start_time
print("time_fit",elapsed_time_fit)
start_time=time.perf_counter()
predict=model.predict(test_df_vec)
end_time=time.perf_counter()
speed=(end_time-start_time)+elapsed_time_t
per_review=speed/len(test_df)*1000
print("ms per review",per_review)
print("total_train_time",elapsed_time_fit+elapsed_time)
acc=accuracy_score(test_df["label"],predict)
print("Accuracy:",acc)
f1=f1_score(test_df["label"],predict)
print("F1 score:",f1)
joblib.dump((tfidf,model),"results/tfidf_lr.joblib")
size_mb=Path("results/tfidf_lr.joblib").stat().st_size/1_000_000
print("size_mb",size_mb)
filter=predict!=test_df["label"]
errors=test_df[filter].copy()
errors["predicted_label"]=predict[filter]
errors=errors.reset_index(drop=True)
print(len(errors))
for i in range(1):
    print(errors["label"][i])
    print("predicted:",errors["predicted_label"][i])
    print(errors["review"][i][:1000])
    print("----")

#test on prediction and true label
test_df["word_count"]=test_df["review"].str.split().str.len()
filter=predict!=test_df["label"]
errors=test_df[filter].copy()
errors["predicted_label"]=predict[filter]
errors=errors.reset_index(drop=True)
test_df["is_wrong"]=predict!=test_df["label"]
under_100=test_df[test_df['word_count']<=100]
between_300=test_df[
    (test_df['word_count']>100) &
    (test_df['word_count']<300)
    ]
over_300=test_df[test_df['word_count']>=300]
print("short review",len(under_100),under_100["is_wrong"].mean()*100)
print("long review",len(over_300),over_300["is_wrong"].mean()*100)
print("medium review",len(between_300),between_300["is_wrong"].mean()*100)
#tfidf metrics
results={"Model_Name:":"TF-IDF + Logistic Regression","Accuracy":acc,"F1":f1,"Train_time_s":elapsed_time_fit+elapsed_time,"ms_per_review":per_review,"size_mb":size_mb}
with open("results/tfidf_metrics.json", "w") as f:
    json.dump(results, f, indent=2)

#distilbert metrics
results={"Model:":"DistilBERT Fine-tuned, 2 epochs, max_length=512","accuracy:":0.9387,"F1:":0.9379,"Train_time_s:":2232,"train_hardware": "2x Tesla T4 on Kaggle, fp16","ms_per_review:":363,
         "speed_note:":"CPU, 200-review sample, batch size 8","size_mb:":267.83}
with open("results/distilbert_metrics.json","w") as f:
    json.dump(results,f,indent=2)

print(test_df["review"][0][:100])
print(test_df["label"][:10].tolist())
#testing reviews
"""
test_reviews = [
    "This movie is bad.",
    "This movie isn't bad.",
    "This movie is not bad.",
    "This movie is absolutely terrible.",
    "This movie is excellent."
]

review_vec = tfidf.transform(test_reviews)

predictions = model.predict(review_vec)

for review, prediction in zip(test_reviews, predictions):
    print(review)
    print("Prediction:", prediction)
    print("----")

#test the coefficients learned
features=tfidf.get_feature_names_out()
coefficients=model.coef_[0]
for word in ["bad","isn't","isn't bad","not bad","excellent"]:
    print(word,word in features)
    if word in features:
        index=list(features).index(word)
        print(word,coefficients[index])
"""
