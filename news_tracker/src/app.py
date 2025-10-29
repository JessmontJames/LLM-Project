import streamlit as st
import pandas as pd

st.title("🌐 Global News Topic Tracker")

# Load the news data
df = pd.read_csv("data/news_data.csv")

st.subheader("Latest News Articles")
st.dataframe(df[['title', 'source', 'date', 'link']])

st.markdown("### Top Headlines")
for idx, row in df.iterrows():
    st.write(f"**{row['title']}** ({row['source']})")
    st.write(f"[Read more]({row['link']})\n")
