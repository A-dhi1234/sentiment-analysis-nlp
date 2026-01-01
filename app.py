import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load XLS file
df = pd.read_csv("sentiment_analysis_nlp.csv")


# Convert labels to numbers
df['label'] = df['label'].map({'positive': 1, 'negative': 0})

# Train model
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
y = df['label']

model = MultinomialNB()
model.fit(X, y)

# UI
st.title("Sentiment Analysis App")
st.write("Enter text to predict sentiment")

user_text = st.text_area("Text")

if st.button("Predict"):
    vec = vectorizer.transform([user_text])
    pred = model.predict(vec)

    if pred[0] == 1:
        st.success("Positive 😊")
    else:
        st.error("Negative 😞")
