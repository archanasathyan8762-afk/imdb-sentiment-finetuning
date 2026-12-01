from data_loader import load_splits
from sklearn.feature_extraction.text import TfidfVectorizer
train_df,test_df=load_splits()
tfidf=TfidfVectorizer(max_features=20000,ngram_range=(1,2))
train_df_vec=tfidf.fit_transform(train_df["review"])
test_df_vec=tfidf.transform(test_df["review"])
print(train_df_vec.shape)
print(test_df_vec.shape)