# IMPORT LIBRARIES
import pandas as pd
import re
import nltk
import numpy as np

from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression

# DOWNLOAD NLTK RESOURCES
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger")

# LOAD DATASET
df = pd.read_csv("ecommerce_chatbot_dataset.csv")

# NLP SETUP
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# POS mapping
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

# NLP PREPROCESSING FUNCTION
def nlp_process(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]

    tokens = [stemmer.stem(w) for w in tokens]

    pos_tags = pos_tag(tokens)
    tokens = [lemmatizer.lemmatize(word, get_wordnet_pos(pos))
              for word, pos in pos_tags]

    return " ".join(tokens)

# Apply preprocessing
df["clean_query"] = df["user_query"].apply(nlp_process)

# TF-IDF VECTORIZATION
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(df["clean_query"])

# INTENT CLASSIFICATION (ML)
y_intent = df["intent"]

intent_model = LogisticRegression(max_iter=1000)
intent_model.fit(X, y_intent)

# CHATBOT FUNCTION
def chatbot():
    print("\n E-Commerce Chatbot")
    print("Features: Order Tracking | Return Policy | Refund Status")
    print("Type 'quit' to exit\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "quit":
            print("Chatbot: Thank you for shopping with us. Bye!")
            break

        # NLP preprocess
        user_clean = nlp_process(user_input)

        # Vectorize input
        user_vec = vectorizer.transform([user_clean])

        # Predict intent
        predicted_intent = intent_model.predict(user_vec)[0]

        # Filter responses by intent
        intent_df = df[df["intent"] == predicted_intent]

        # If no intent match found
        if intent_df.empty:
            print("Chatbot: Sorry, I couldn't understand your query.")
            continue

        # Similarity matching
        intent_vectors = vectorizer.transform(intent_df["clean_query"])
        similarity = cosine_similarity(user_vec, intent_vectors)

        best_index = np.argmax(similarity)
        best_score = np.max(similarity)

        # Confidence threshold
        if best_score < 0.3:
            print("Chatbot: Sorry, I couldn't understand your query clearly.")
            continue

        response = intent_df.iloc[best_index]["bot_response"]

        print(f"Chatbot [{predicted_intent.replace('_',' ').title()}]: {response}")

# RUN CHATBOT
if __name__ == "__main__":
    chatbot()
