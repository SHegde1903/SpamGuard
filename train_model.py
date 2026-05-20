import pandas as pd
import re
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# ----------------------------
# 🔄 Load and combine datasets
# ----------------------------

# 1️⃣ Load sms.tsv
sms = pd.read_csv("data/sms.tsv", sep='\t', header=None, names=['label', 'message'])
sms.dropna(subset=['label', 'message'], inplace=True)
sms['label'] = sms['label'].map({'ham': 0, 'spam': 1})
print(f"✅ Loaded sms.tsv: {sms.shape[0]} rows")

# 2️⃣ Load spam.csv
spam = pd.read_csv("data/spam.csv", encoding='latin-1')
spam = spam[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
spam.dropna(subset=['label', 'message'], inplace=True)
spam['label'] = spam['label'].map({'ham': 0, 'spam': 1})
print(f"✅ Loaded spam.csv: {spam.shape[0]} rows")

# 3️⃣ Load combined_sms_dataset.tsv
combined = pd.read_csv("data/combined_sms_dataset.tsv", sep='\t')
combined.dropna(subset=['label', 'message'], inplace=True)
print(f"✅ Loaded combined_sms_dataset.tsv: {combined.shape[0]} rows")

# 🔗 Combine all three datasets
full_data = pd.concat([sms, spam, combined], ignore_index=True)
print(f"🔗 Combined dataset rows before cleaning: {full_data.shape[0]}")

# 🧹 Drop rows with missing label/message
full_data.dropna(subset=['label', 'message'], inplace=True)

# 🧽 Preprocess messages
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)          # remove special chars
    text = re.sub(r"\s+", " ", text)                    # collapse multiple spaces
    return text.strip()

full_data['message'] = full_data['message'].astype(str).apply(clean_text)

# 🚮 Remove duplicates & reset index
full_data.drop_duplicates(subset=['message'], inplace=True)
full_data.reset_index(drop=True, inplace=True)
print(f"✅ Final dataset size after cleaning: {full_data.shape[0]} rows")

# 💾 Save final combined dataset
full_data.to_csv("data/final_combined_dataset.tsv", sep='\t', index=False)
print("🎉 Combined dataset saved as data/final_combined_dataset.tsv")

# ----------------------------
# ✅ Train/Test split & model training
# ----------------------------

X = full_data['message']
y = full_data['label']

tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

model = MultinomialNB()
model.fit(X_train, y_train)

# 🏆 Evaluate model
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
cm = confusion_matrix(y_test, preds)
print(f"✅ Model Accuracy: {acc*100:.2f}%")
print(f"Confusion Matrix:\n{cm}")

# 💾 Save model, vectorizer, accuracy & confusion matrix
with open("spam_model.pkl", "wb") as f:
    pickle.dump((tfidf, model, acc, cm), f)

print("🎉 Model, vectorizer, accuracy, and confusion matrix saved as spam_model.pkl")

# ----------------------------
# 🗑️ Delete original dataset files after merging
# ----------------------------
try:
    os.remove("data/sms.tsv")
    os.remove("data/spam.csv")
    os.remove("data/combined_sms_dataset.tsv")
    print("🗑️ Original dataset files deleted. Only final_combined_dataset.tsv kept.")
except Exception as e:
    print(f"⚠️ Could not delete one or more files: {e}")
