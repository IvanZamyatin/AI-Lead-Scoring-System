# AI-Powered Market Intelligence & Lead Scoring System
# ------------------------------------------------------
# Streamlit app + ML pipeline (resume-ready project)

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ----------------------------
# 1. SAMPLE DATA GENERATION
# ----------------------------

def generate_sample_data(n=500):
    np.random.seed(42)
    industries = ["SaaS", "Fintech", "Healthcare", "E-commerce", "Manufacturing"]

    data = pd.DataFrame({
        "company_name": [f"Company_{i}" for i in range(n)],
        "industry": np.random.choice(industries, n),
        "employee_count": np.random.randint(5, 5000, n),
        "website_traffic_score": np.random.randint(1, 100, n),
        "funding_stage": np.random.choice(["Seed", "Series A", "Series B", "Public"], n),
        "annual_revenue_mil": np.random.randint(1, 500, n)
    })

    # synthetic target: high value lead
    data["is_high_value"] = (
        (data["employee_count"] > 200) &
        (data["website_traffic_score"] > 50) &
        (data["annual_revenue_mil"] > 50)
    ).astype(int)

    return data

# ----------------------------
# 2. DATA PREPROCESSING
# ----------------------------

def preprocess(df):
    df = df.copy()

    le = LabelEncoder()
    df["industry"] = le.fit_transform(df["industry"])
    df["funding_stage"] = LabelEncoder().fit_transform(df["funding_stage"])

    X = df.drop(columns=["company_name", "is_high_value"])
    y = df["is_high_value"]

    return X, y, le

# ----------------------------
# 3. TRAIN MODEL
# ----------------------------

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    return model, accuracy

# ----------------------------
# 4. SCORING FUNCTION
# ----------------------------

def score_leads(model, X):
    scores = model.predict_proba(X)[:, 1]
    return scores

# ----------------------------
# 5. STREAMLIT UI
# ----------------------------

st.title("AI Lead Scoring System 🚀")

# Load data
 data = generate_sample_data()

st.subheader("Raw Data")
st.dataframe(data.head())

# Preprocess
X, y, encoder = preprocess(data)

# Train
model, acc = train_model(X, y)

st.write(f"Model Accuracy: {acc:.2f}")

# Score leads
scores = score_leads(model, X)
data["lead_score"] = scores

# Rank leads
ranked = data.sort_values(by="lead_score", ascending=False)

st.subheader("Top Leads")
st.dataframe(ranked[["company_name", "industry", "lead_score"]].head(10))

# Filter
st.subheader("Filter by Industry")
industry_filter = st.selectbox("Select Industry", data["industry"].unique())
filtered = ranked[ranked["industry"] == industry_filter]
st.dataframe(filtered[["company_name", "lead_score"]].head(10))

# Export
st.download_button(
    label="Download Leads CSV",
    data=ranked.to_csv(index=False),
    file_name="lead_scores.csv",
    mime="text/csv"
)

# ----------------------------
# END PROJECT
# ----------------------------