import pandas as pd 
from data_loader import clean_text,load_splits
file_path="data/IMDB Dataset.csv"
data=pd.read_csv(file_path)
print(data.head())
print("Dataset Information:")
data.info()
#loading dataset
print("\nDataset Shape:",data.shape)
print("\nColumn Names:",data.columns)
print("\nSentiment Distribution:",data["sentiment"].value_counts())
#dataset exploration
print("\nMissing Values")
print(data.isnull().sum())
print("\nDuplicate Reviews")
print(data.duplicated().sum())
#cleaning duplicate reviews
before=data.shape[0]
print("\nbefore:",before)
data=data.drop_duplicates()
data=data.reset_index(drop=True)
print("\n after removing duplicates",data.shape)
print("\nremaining duplicates",data.duplicated().sum())
print(data["review"].str.contains("<br />").sum())
data["review"] = data["review"].apply(clean_text)
print(data["review"].str.contains("<br />").sum())

for i in range(3):
    print(data["review"][i][:300])
    print("---")

#to turn labels into numbers
data["label"]=(data["sentiment"]=="positive").astype(int)
print("\n Label:",data["label"].value_counts())

#train/test spliting data
from sklearn.model_selection import train_test_split
x=data["review"]
y=data['sentiment']
train_df,test_df=train_test_split(
    data,test_size=0.2, random_state=42, stratify=data["label"]
)
print(len(train_df),len(test_df),train_df["label"].value_counts(),test_df["label"].value_counts())

train_df, test_df = load_splits()
print(len(train_df), len(test_df))
print(train_df.index[:5])

print(train_df["review"].str.contains("not good", case=False).sum())
print(train_df["review"].str.contains("not bad", case=False).sum())

subset = train_df[train_df["review"].str.contains("not bad", case=False)]
print(len(subset), subset["label"].mean())
subset_g = train_df[train_df["review"].str.contains("not good", case=False)]
print(len(subset_g), subset_g["label"].mean())