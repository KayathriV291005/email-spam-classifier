import pandas as pd
import numpy as np
import nltk
import string
import matplotlib.pyplot as plt
print("Program started......")
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
nltk.download('stopwords')
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[['v1', 'v2']]
data.columns = ['label', 'message']
data['label'] = data['label'].map({'ham': 0, 'spam': 1})
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))
def preprocess(text):
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in string.punctuation)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)
data['clean_message'] = data['message'].apply(preprocess)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean_message'])
y = data['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
lr_pred = lr_model.predict(X_test)
svm_pred = svm_model.predict(X_test)
print("Naive Bayes Accuracy:", accuracy_score(y_test, nb_pred))
print("Logistic Regression Accuracy:", accuracy_score(y_test, lr_pred))
print("SVM Accuracy:", accuracy_score(y_test, svm_pred))
print("\nClassification Report (SVM):")
print(classification_report(y_test, svm_pred))
cm = confusion_matrix(y_test, svm_pred)
plt.imshow(cm)
plt.title("Confusion Matrix - SVM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()
def predict_email(text):
    text = preprocess(text)
    text_vec = vectorizer.transform([text])
    result = svm_model.predict(text_vec)
    if result[0] == 1:
        return "SPAM"
    else:
        return "NOT SPAM"
print("\n------EMAIL SPAM CLASSIFIER------")
user_input=input("Enter the email text: ")
output= predict_email(user_input)
print("\n Predicted Result: ")
print("The email is: ",output)