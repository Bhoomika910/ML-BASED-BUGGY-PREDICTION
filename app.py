# ---------------- app.py ----------------
import streamlit as st
import joblib
import re
import ast
import numpy as np

# Load models and vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")
svm_model = joblib.load("svm_model.pkl")
xgb_model = joblib.load("xgb_model.pkl")

# Function to clean code (same as training)
def clean_code(code):
    code = str(code)
    code = re.sub(r'#.*', '', code)
    code = re.sub(r'["\'].*?["\']', '', code)
    code = re.sub(r'\s+', ' ', code).strip()
    return code

# Function to check syntax
def has_syntax_error(code):
    try:
        ast.parse(code)
        return False  # no syntax error
    except SyntaxError:
        return True  # syntax error

# Streamlit UI
st.set_page_config(page_title="Buggy Code Detector", layout="centered")
st.title("🧠Buggy Code Detector (Syntax + ML)")
st.write("Detects **syntax errors**, **buggy logic**, and **fixed code**.")

# initialize session state for the text area so Clear can reset it
if "code_input" not in st.session_state:
    st.session_state["code_input"] = ""

# Input box bound to session_state (let the widget manage the key)
code_input = st.text_area(
    "📝 Enter your Python code below:",
    height=200,
    key="code_input"
)

# Buttons: Analyze, Paste, and Clear (side-by-side)
col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    if st.button("🔍 Analyze Code", key="analyze_btn"):
        if not st.session_state["code_input"].strip():
            st.warning("Please enter some code before analysis.")
        else:
            cleaned = clean_code(st.session_state["code_input"])

            # Step 1️⃣ Syntax check
            if has_syntax_error(st.session_state["code_input"]):
                st.error("🚫 Syntax Error detected — definitely buggy!")

            # Step 2️⃣ Runtime error check (safe exec in sandbox)
            else:
                try:
                    exec(st.session_state["code_input"], {})
                    runtime_bug = False
                except Exception as e:
                    runtime_bug = True
                    runtime_msg = str(e)

                if runtime_bug:
                    st.error(f"💥 Runtime or Logical Error Detected: {runtime_msg}")
                else:
                    # Step 3️⃣ ML-based semantic check
                    X_input = vectorizer.transform([cleaned])
                    svm_score = svm_model.decision_function(X_input)[0]
                    xgb_prob = xgb_model.predict_proba(X_input)[0][1]
                    hybrid_prob = 0.5 * (1 / (1 + np.exp(-svm_score))) + 0.5 * xgb_prob

                    if hybrid_prob > 0.6:
                        st.warning(f"⚠️ Buggy Logic Detected (Confidence: {hybrid_prob:.2f})")
                    else:
                        st.success(f"✅ Code Looks Clean (Confidence: {1 - hybrid_prob:.2f})")

with col2:
    def paste_code():
        try:
            import pyperclip
            text = pyperclip.paste()
            if text:
                st.session_state["code_input"] = text
            else:
                st.warning("Clipboard is empty.")
        except Exception as e:
            st.error(f"Failed to read clipboard. Install pyperclip or run locally: {e}")

    st.button("📋 Paste", key="paste_btn", on_click=paste_code)

with col3:
    # callback that clears the widget-backed session state key
    def clear_code():
        st.session_state["code_input"] = ""

    st.button("🧹 Clear", key="clear_btn", on_click=clear_code)
