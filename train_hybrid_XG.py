# ---------------- train_hybrid_XG.py ----------------
import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Load dataset
file_path = r"C:\Users\ninga\Downloads\archive\cleaned_code_bug_fix_pairs.csv"
df = pd.read_csv(file_path)
df.dropna(subset=["buggy_code", "fixed_code"], inplace=True)
df.reset_index(drop=True, inplace=True)

# 2️⃣ Clean code (remove comments, strings, etc.)
def clean_code(code):
    code = str(code)
    code = re.sub(r'#.*', '', code)
    code = re.sub(r'["\'].*?["\']', '', code)
    code = re.sub(r'\s+', ' ', code).strip()
    return code

df["buggy_code"] = df["buggy_code"].apply(clean_code)
df["fixed_code"] = df["fixed_code"].apply(clean_code)

# 3️⃣ Combine buggy & fixed code into one labeled dataset
buggy_df = pd.DataFrame({"code": df["buggy_code"], "label": 1})
fixed_df = pd.DataFrame({"code": df["fixed_code"], "label": 0})
combined_df = pd.concat([buggy_df, fixed_df], ignore_index=True)

# 4️⃣ Vectorize code (TF-IDF)
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(combined_df["code"])
y = combined_df["label"]

# 5️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Train SVM + XGBoost models
print("\nTraining SVM model...")
svm_model = LinearSVC()
svm_model.fit(X_train, y_train)

print("Training XGBoost model...")
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)

# 7️⃣ Evaluate models
svm_pred = svm_model.predict(X_test)
xgb_pred = xgb_model.predict(X_test)

print("\nSVM Accuracy:", accuracy_score(y_test, svm_pred))
print("XGBoost Accuracy:", accuracy_score(y_test, xgb_pred))
print("\nClassification Report (SVM):\n", classification_report(y_test, svm_pred))
print("\nClassification Report (XGBoost):\n", classification_report(y_test, xgb_pred))

# 8️⃣ Save models and vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
joblib.dump(svm_model, "svm_model.pkl")
joblib.dump(xgb_model, "xgb_model.pkl")

print("\n✅ Training complete! Models saved successfully.")
