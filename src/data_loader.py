import re
import pandas as pd
from sklearn.model_selection import train_test_split

def clean_text(text):
    text=re.sub(r"<.*?>"," ",text)
    text=re.sub(r"\s+"," ",text)
    return text.strip()

def load_splits(file_path="data/IMDB Dataset.csv"):
    data=pd.read_csv(file_path)
    data=data.drop_duplicates()
    data["review"]=data["review"].apply(clean_text)
    data["label"]=(data["sentiment"]=="positive").astype(int)
    train_df,test_df=train_test_split(
        data,test_size=0.2, random_state=42, stratify=data["label"]
    )
    train_df=train_df.reset_index(drop=True)
    test_df=test_df.reset_index(drop=True)
    return train_df,test_df

