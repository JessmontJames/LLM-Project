from transformers import pipeline
import pandas as pd

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

df = pd.read_csv("../data/news_data.csv")
df['summary'] = df['snippet'].apply(lambda x: summarizer(x, max_length=50, min_length=20, do_sample=False)[0]['summary_text'])
df.to_csv("../data/news_summarized.csv", index=False)
