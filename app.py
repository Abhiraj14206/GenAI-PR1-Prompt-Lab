from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm_utils import MODEL_ID, classify_tweet, generate_text, parse_sentiment, validate_config

load_dotenv()
ROOT = Path(__file__).parent
FEEDBACK_PATH = ROOT / "feedback.csv"

st.set_page_config(page_title="Prompt Lab | Generative AI PR1", page_icon="🧪", layout="wide")
st.title("🧪 Prompt Lab")
st.caption("Generative AI PR1 · Gemini-powered prompting experiments and feedback loop")

def read_feedback() -> pd.DataFrame:
    if FEEDBACK_PATH.exists():
        try:
            return pd.read_csv(FEEDBACK_PATH)
        except Exception:
            pass
    return pd.DataFrame(columns=["timestamp", "technique", "rating", "comment", "model_id"])

def append_feedback(technique: str, rating: int, comment: str) -> None:
    row = pd.DataFrame([{
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "technique": technique, "rating": rating,
        "comment": comment, "model_id": MODEL_ID
    }])
    old = read_feedback()
    pd.concat([old, row], ignore_index=True).to_csv(FEEDBACK_PATH, index=False)

tabs = st.tabs(["Playground", "Tweet Classifier", "Feedback Dashboard", "About"])

with tabs[0]:
    st.subheader("Prompt Playground")
    technique = st.selectbox("Prompting technique", ["zero-shot", "one-shot", "few-shot", "role-json", "cot"])
    prompt = st.text_area("Your prompt", "Explain generative AI in simple words with one example.", height=130)
    c1, c2, c3 = st.columns(3)
    temperature = c1.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
    top_p = c2.slider("Top-P", 0.0, 1.0, 0.95, 0.05)
    max_tokens = c3.slider("Max output tokens", 64, 1024, 256, 32)
    if st.button("Generate response", type="primary"):
        try:
            validate_config()
            with st.spinner("Calling Gemini..."):
                result = generate_text(prompt, temperature=temperature, top_p=top_p, max_output_tokens=max_tokens)
            st.session_state["last_playground"] = result
            st.session_state["last_technique"] = technique
        except Exception as e:
            st.error(f"Gemini request failed: {e}")
    if "last_playground" in st.session_state:
        r = st.session_state["last_playground"]
        st.markdown("**Gemini response**")
        st.write(r["text"])
        a, b, c = st.columns(3)
        a.metric("Latency", f'{r["latency_seconds"]} s')
        b.metric("Prompt tokens", r["prompt_tokens"] if r["prompt_tokens"] is not None else "N/A")
        c.metric("Output tokens", r["output_tokens"] if r["output_tokens"] is not None else "N/A")
        st.caption(f'Model: {r["model"]}')

with tabs[1]:
    st.subheader("Airline Tweet Classifier")
    tweet = st.text_area("Enter an airline tweet", "The flight was delayed and customer service did not help.")
    selected = st.selectbox("Prompt technique", ["zero-shot", "one-shot", "few-shot", "role-json", "cot"], key="classifier_technique")
    with st.expander("View prompt design"):
        st.write("The classifier asks Gemini to choose positive, neutral, or negative and return JSON. Few-shot includes six fixed examples that are not taken from the held-out test set.")
    if st.button("Classify tweet"):
        try:
            validate_config()
            with st.spinner("Classifying..."):
                result = classify_tweet(tweet, selected)
            st.session_state["last_classification"] = result
            st.session_state["last_classification_technique"] = selected
        except Exception as e:
            st.error(f"Gemini request failed: {e}")
    if "last_classification" in st.session_state:
        r = st.session_state["last_classification"]
        st.write(r["text"])
        st.caption(f'Latency: {r["latency_seconds"]} s · Tokens: {r["total_tokens"] or "N/A"}')

with tabs[2]:
    st.subheader("Feedback Dashboard")
    fb = read_feedback()
    if fb.empty:
        st.info("No ratings yet. Generate a response in Playground, then submit a rating below.")
    else:
        st.metric("Total ratings", len(fb))
        st.metric("Positive rate (4–5)", f'{(fb["rating"].ge(4).mean() * 100):.1f}%')
        st.bar_chart(fb.groupby("technique")["rating"].mean())
        st.dataframe(fb, use_container_width=True)
        st.download_button("Download feedback.csv", fb.to_csv(index=False).encode("utf-8"), "feedback.csv", "text/csv")
    st.divider()
    st.markdown("**Submit a rating for the latest Playground response**")
    rating_technique = st.selectbox("Technique rated", ["zero-shot", "one-shot", "few-shot", "role-json", "cot"], key="feedback_tech")
    rating = st.slider("How useful was the response?", 1, 5, 4)
    comment = st.text_input("Comment (optional)")
    if st.button("Save feedback"):
        append_feedback(rating_technique, rating, comment)
        st.success("Feedback saved to feedback.csv. Refresh the dashboard to see the updated chart.")

with tabs[3]:
    st.subheader("About this project")
    st.markdown("""
**Goal:** compare prompt designs and sampling settings using Gemini, then use user ratings to improve a prompt.

**Tabs:** Playground · Tweet Classifier · Feedback Dashboard · About

**Safety:** the API key is loaded from `.env`; it is never displayed in the interface. Do not commit `.env`.

**Model:** set the exact current Flash / Flash-Lite model ID in `.env` after checking Google AI Studio on the day you run the project.

**Dataset:** use the Kaggle Twitter US Airline Sentiment dataset. The notebook samples 10 rows per sentiment with `random_state=42`. Do not upload private or personal information.
""")
