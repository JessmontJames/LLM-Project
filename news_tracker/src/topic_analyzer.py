import pandas as pd
import re

df = pd.read_csv("../data/news_data.csv")

# Simple cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

df['clean_title'] = df['title'].apply(clean_text)
print(df.head())
