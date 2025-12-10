# main.py — POS FAQ Chatbot
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ----------------------------
# Step 0: Download NLTK Data
# ----------------------------
nltk.download('punkt')
nltk.download('punkt_tab')      # IMPORTANT FIX
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# ----------------------------
# Step 1: FAQ Data
# ----------------------------
faqs = {
    "What is a POS system?": "A POS (Point of Sale) system is software and hardware that allows businesses to complete sales transactions.",
    "How do I add a new product?": "Go to the Products section, click 'Add New Product', fill in details, and save.",
    "Can I generate sales reports?": "Yes, navigate to the Reports section and select the type of sales report you want.",
    "How do I process a return?": "Go to the Sales section, select the transaction, and click 'Return' to process it.",
    "Does the system support multiple users?": "Yes, you can add multiple user accounts with different permission levels.",
    "Can I integrate payment methods?": "Yes, the POS system supports multiple payment integrations like cash, card, and digital wallets."
}

# ----------------------------
# Step 2: Preprocessing
# ----------------------------
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

questions = list(faqs.keys())
answers = list(faqs.values())
preprocessed_questions = [preprocess(q) for q in questions]

# ----------------------------
# Step 3: TF-IDF Vectorizer
# ----------------------------
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(preprocessed_questions)

# ----------------------------
# Step 4: Chatbot Logic
# ----------------------------
def get_answer(user_input):
    user_input_proc = preprocess(user_input)
    user_vec = vectorizer.transform([user_input_proc])

    similarities = cosine_similarity(user_vec, tfidf_matrix)
    best_idx = np.argmax(similarities)

    if similarities[0][best_idx] < 0.20:  # threshold
        return "Sorry, I don't know the answer to that."

    return answers[best_idx]

# ----------------------------
# Step 5: CLI Chat Interface
# ----------------------------
print("📌 POS FAQ Chatbot (type 'quit' to exit)")
print("---------------------------------------------------")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        print("Chatbot: Goodbye!")
        break

    answer = get_answer(user_input)
    print("Chatbot:", answer)
    print()
