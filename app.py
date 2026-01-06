import streamlit as st
import pandas as pd
import numpy as np
import re
import nltk

from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression

# -------------------------------
# NLTK DOWNLOADS (RUN ONCE)
# -------------------------------
#nltk.download("punkt")
#nltk.download("stopwords")
#nltk.download("wordnet")
#nltk.download("averaged_perceptron_tagger")

# -------------------------------
# LOAD DATASET
# -------------------------------
df = pd.read_csv("ecommerce_chatbot_dataset.csv")

# -------------------------------
# NLP SETUP
# -------------------------------
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def nlp_process(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]

    tokens = [stemmer.stem(w) for w in tokens]

    pos_tags = pos_tag(tokens)
    tokens = [
        lemmatizer.lemmatize(word, get_wordnet_pos(pos))
        for word, pos in pos_tags
    ]

    return " ".join(tokens)

# -------------------------------
# PREPROCESS DATA
# -------------------------------
df["clean_query"] = df["user_query"].apply(nlp_process)

# -------------------------------
# TF-IDF + INTENT MODEL
# -------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(df["clean_query"])

intent_model = LogisticRegression(max_iter=1000)
intent_model.fit(X, df["intent"])

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="E-Commerce Chatbot", page_icon="🛒")
st.title("🛒 E-Commerce Chatbot")
st.write("Features: Order Tracking | Return Policy | Refund Status")

user_input = st.text_input("You:", placeholder="Ask your question here...")

if user_input:
    user_clean = nlp_process(user_input)
    user_vec = vectorizer.transform([user_clean])

    predicted_intent = intent_model.predict(user_vec)[0]

    intent_df = df[df["intent"] == predicted_intent]

    if intent_df.empty:
        st.error(" Sorry, I couldn't understand your query.")
    else:
        intent_vectors = vectorizer.transform(intent_df["clean_query"])
        similarity = cosine_similarity(user_vec, intent_vectors)

        best_score = np.max(similarity)
        best_index = np.argmax(similarity)

        if best_score < 0.3:
            st.warning(" Sorry, I couldn't understand your query clearly.")
        else:
            response = intent_df.iloc[best_index]["bot_response"]
            st.success(f" {response}")
