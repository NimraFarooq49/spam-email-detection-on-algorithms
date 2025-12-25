# =========================================
# Spam Email Detection App (Multiple Models, No Vectorization)
# =========================================

import streamlit as st
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
import joblib

import warnings
warnings.filterwarnings("ignore")
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# =========================================
# Feature Engineering
# =========================================
spam_keywords = ["win","free","prize","cash","urgent","call now","congratulations","credit","offer","selected"]

def clean_text(text):
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in string.punctuation)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

def extract_features(text):
    text_len = len(text)
    num_exclamations = text.count('!')
    num_digits = sum(c.isdigit() for c in text)
    num_keywords = sum(text.count(word) for word in spam_keywords)
    return [text_len, num_exclamations, num_digits, num_keywords]

# =========================================
# Load dataset and train models
# =========================================
@st.cache_data
def train_models():
    data = pd.read_csv("/kaggle/input/sms-spam-collection-dataset/spam.csv", encoding="latin-1")
    data = data[['v1','v2']]
    data.columns = ['label','text']
    data['label'] = data['label'].map({'spam':1, 'ham':0})
    data['clean_text'] = data['text'].apply(clean_text)
    features = data['clean_text'].apply(extract_features)
    X = list(features)
    y = data['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)

    # SVM
    svm = SVC(kernel='linear', probability=True)
    svm.fit(X_train, y_train)

    # Logistic Regression
    lr = LogisticRegression(max_iter=200)
    lr.fit(X_train, y_train)

    # Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)

    # Save models
    joblib.dump(dt, "decision_tree.pkl")
    joblib.dump(svm, "svm.pkl")
    joblib.dump(lr, "logistic_regression.pkl")
    joblib.dump(nb, "naive_bayes.pkl")

    return dt, svm, lr, nb

# Train and cache models
dt_model, svm_model, lr_model, nb_model = train_models()

# =========================================
# Streamlit UI
# =========================================
st.set_page_config(page_title="Spam Detector", page_icon="📧")
st.title("📧 Spam Email Detection App (No Vectorization)")

user_input = st.text_area("Enter your email/message:")

model_choice = st.selectbox(
    "Choose Model:",
    ("Decision Tree", "SVM", "Logistic Regression", "Naive Bayes")
)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
    else:
        features = extract_features(user_input)

        if model_choice == "Decision Tree":
            pred = dt_model.predict([features])[0]
        elif model_choice == "SVM":
            pred = svm_model.predict([features])[0]
        elif model_choice == "Logistic Regression":
            pred = lr_model.predict([features])[0]
        else:
            pred = nb_model.predict([features])[0]

        result = "🚫 Spam" if pred==1 else "✅ Not Spam"
        st.success(f"Prediction: {result}")
