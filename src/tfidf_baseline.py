from data_loader import load_splits
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score
train_df,test_df=load_splits()
tfidf=TfidfVectorizer(max_features=20000,ngram_range=(1,2))
train_df_vec=tfidf.fit_transform(train_df["review"])
test_df_vec=tfidf.transform(test_df["review"])
print(train_df_vec.shape)
print(test_df_vec.shape)
model=LogisticRegression(max_iter=1000)
model.fit(train_df_vec,train_df["label"])
predict=model.predict(test_df_vec)
print("Accuracy:", accuracy_score(test_df["label"],predict))
print("F1 score:",f1_score(test_df["label"],predict))