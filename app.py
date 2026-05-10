import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from collections import Counter
import re
import os
from dotenv import load_dotenv
import anthropic

load_dotenv()

# Download NLTK data
@st.cache_resource
def download_nltk():
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    return SentimentIntensityAnalyzer()

st.set_page_config(
    page_title="NPS Driver Analysis",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #0d0f12; color: #e8e6e0; }
    .block-container { padding-top: 2rem; }
    section[data-testid="stSidebar"] { background-color: #161a1f; }
    .metric-card {
        background: #161a1f;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 8px;
        padding: 1.25rem;
        text-align: center;
    }
    .metric-num {
        font-size: 2rem;
        font-weight: 600;
        color: #c8f5a0;
        line-height: 1;
    }
    .metric-label {
        font-size: 12px;
        color: #7a7d82;
        margin-top: 4px;
        font-family: monospace;
        letter-spacing: 0.05em;
    }
    .insight-box {
        background: #161a1f;
        border: 1px solid rgba(200,245,160,0.2);
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        margin-top: 1rem;
        font-size: 15px;
        color: #b0b3b8;
        line-height: 1.7;
    }
    .stButton button {
        background-color: #c8f5a0 !important;
        color: #0d0f12 !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 4px !important;
    }
    h1, h2, h3 { color: #e8e6e0 !important; }
    .stSelectbox label, .stSlider label { color: #7a7d82 !important; }
    .stDataFrame { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

sia = download_nltk()

# Load data
@st.cache_data
def load_data():
    from data_loader import get_reviews
    return get_reviews()

st.markdown("### 📊 NPS Driver Analysis")
st.markdown("<p style='color:#7a7d82; margin-top:-0.5rem; margin-bottom:2rem;'>Identify what drives customer satisfaction and dissatisfaction from review data.</p>", unsafe_allow_html=True)

with st.spinner("Loading review data..."):
    df = load_data()

# Sidebar filters
with st.sidebar:
    st.markdown("#### 🎛️ Filters")
    categories = ["All"] + sorted(df["category"].unique().tolist())
    selected_cat = st.selectbox("Product Category", categories)
    rating_range = st.slider("Star Rating", 1, 5, (1, 5))
    st.markdown("---")
    st.markdown("#### 📌 About")
    st.markdown("<p style='color:#7a7d82; font-size:13px;'>Built on Amazon product review data. Sentiment scored using VADER NLP. AI insights powered by Claude.</p>", unsafe_allow_html=True)

# Filter data
filtered = df.copy()
if selected_cat != "All":
    filtered = filtered[filtered["category"] == selected_cat]
filtered = filtered[filtered["rating"].between(rating_range[0], rating_range[1])]

# Sentiment scoring
@st.cache_data
def score_sentiment(texts):
    scores = []
    for text in texts:
        score = sia.polarity_scores(str(text))["compound"]
        scores.append(score)
    return scores

filtered = filtered.copy()
filtered["sentiment"] = score_sentiment(filtered["review_text"].tolist())
filtered["sentiment_label"] = filtered["sentiment"].apply(
    lambda x: "Positive" if x >= 0.05 else ("Negative" if x <= -0.05 else "Neutral")
)

# NPS simulation: promoters = 5 stars, detractors = 1-2 stars
promoters = len(filtered[filtered["rating"] == 5])
detractors = len(filtered[filtered["rating"] <= 2])
total = len(filtered)
nps = round(((promoters - detractors) / total) * 100) if total > 0 else 0
avg_sentiment = round(filtered["sentiment"].mean(), 2) if total > 0 else 0
avg_rating = round(filtered["rating"].mean(), 1) if total > 0 else 0

# Metrics row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"<div class='metric-card'><div class='metric-num'>{nps}</div><div class='metric-label'>Simulated NPS</div></div>", unsafe_allow_html=True)
with col2:
    st.markdown(f"<div class='metric-card'><div class='metric-num'>{avg_rating}⭐</div><div class='metric-label'>Avg Rating</div></div>", unsafe_allow_html=True)
with col3:
    st.markdown(f"<div class='metric-card'><div class='metric-num'>{avg_sentiment}</div><div class='metric-label'>Avg Sentiment (-1 to 1)</div></div>", unsafe_allow_html=True)
with col4:
    st.markdown(f"<div class='metric-card'><div class='metric-num'>{total:,}</div><div class='metric-label'>Reviews Analyzed</div></div>", unsafe_allow_html=True)

st.markdown("---")

# Charts row
col_a, col_b = st.columns(2)

with col_a:
    st.markdown("#### Rating Distribution")
    rating_counts = filtered["rating"].value_counts().sort_index()
    fig1 = px.bar(
        x=rating_counts.index,
        y=rating_counts.values,
        labels={"x": "Star Rating", "y": "Count"},
        color=rating_counts.values,
        color_continuous_scale=["#e05c5c", "#e07c5c", "#e0c05c", "#a0d870", "#c8f5a0"],
    )
    fig1.update_layout(
        paper_bgcolor="#0d0f12", plot_bgcolor="#161a1f",
        font_color="#e8e6e0", showlegend=False,
        coloraxis_showscale=False, margin=dict(t=10, b=10)
    )
    fig1.update_xaxes(gridcolor="#1e2329")
    fig1.update_yaxes(gridcolor="#1e2329")
    st.plotly_chart(fig1, use_container_width=True)

with col_b:
    st.markdown("#### Sentiment Breakdown")
    sent_counts = filtered["sentiment_label"].value_counts()
    fig2 = px.pie(
        values=sent_counts.values,
        names=sent_counts.index,
        color=sent_counts.index,
        color_discrete_map={"Positive": "#c8f5a0", "Neutral": "#7a7d82", "Negative": "#e05c5c"},
        hole=0.5
    )
    fig2.update_layout(
        paper_bgcolor="#0d0f12", font_color="#e8e6e0",
        margin=dict(t=10, b=10)
    )
    st.plotly_chart(fig2, use_container_width=True)

# Top keywords
st.markdown("---")
col_c, col_d = st.columns(2)

def extract_keywords(texts, n=15):
    stop = set(stopwords.words("english")) | {"product", "item", "one", "would", "really", "also", "get", "got", "use", "used", "buy", "bought"}
    words = []
    for text in texts:
        tokens = re.findall(r'\b[a-z]{3,}\b', str(text).lower())
        words.extend([w for w in tokens if w not in stop])
    return Counter(words).most_common(n)

with col_c:
    st.markdown("#### 🟢 Top Words in Positive Reviews")
    pos_reviews = filtered[filtered["sentiment_label"] == "Positive"]["review_text"]
    if len(pos_reviews) > 0:
        pos_keywords = extract_keywords(pos_reviews)
        kw_df = pd.DataFrame(pos_keywords, columns=["Keyword", "Count"])
        fig3 = px.bar(kw_df, x="Count", y="Keyword", orientation="h",
                      color="Count", color_continuous_scale=["#6ee7b7", "#c8f5a0"])
        fig3.update_layout(paper_bgcolor="#0d0f12", plot_bgcolor="#161a1f",
                           font_color="#e8e6e0", showlegend=False,
                           coloraxis_showscale=False, margin=dict(t=10, b=10),
                           yaxis=dict(autorange="reversed"))
        fig3.update_xaxes(gridcolor="#1e2329")
        fig3.update_yaxes(gridcolor="#1e2329")
        st.plotly_chart(fig3, use_container_width=True)

with col_d:
    st.markdown("#### 🔴 Top Words in Negative Reviews")
    neg_reviews = filtered[filtered["sentiment_label"] == "Negative"]["review_text"]
    if len(neg_reviews) > 0:
        neg_keywords = extract_keywords(neg_reviews)
        kw_df2 = pd.DataFrame(neg_keywords, columns=["Keyword", "Count"])
        fig4 = px.bar(kw_df2, x="Count", y="Keyword", orientation="h",
                      color="Count", color_continuous_scale=["#e07c5c", "#e05c5c"])
        fig4.update_layout(paper_bgcolor="#0d0f12", plot_bgcolor="#161a1f",
                           font_color="#e8e6e0", showlegend=False,
                           coloraxis_showscale=False, margin=dict(t=10, b=10),
                           yaxis=dict(autorange="reversed"))
        fig4.update_xaxes(gridcolor="#1e2329")
        fig4.update_yaxes(gridcolor="#1e2329")
        st.plotly_chart(fig4, use_container_width=True)

# AI Insight
st.markdown("---")
st.markdown("#### 🤖 AI-Generated Insight")

if st.button("Generate Insight from Claude →"):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        st.error("API key not found.")
        st.stop()

    pos_kw = [k for k, _ in extract_keywords(pos_reviews, 10)] if len(pos_reviews) > 0 else []
    neg_kw = [k for k, _ in extract_keywords(neg_reviews, 10)] if len(neg_reviews) > 0 else []

    sample_pos = pos_reviews.sample(min(5, len(pos_reviews))).tolist() if len(pos_reviews) > 0 else []
    sample_neg = neg_reviews.sample(min(5, len(neg_reviews))).tolist() if len(neg_reviews) > 0 else []

    prompt = f"""You are a customer experience analyst. Analyze this review data and provide actionable insights.

Category filter: {selected_cat}
Rating range: {rating_range[0]} to {rating_range[1]} stars
Total reviews: {total}
Simulated NPS: {nps}
Average sentiment score: {avg_sentiment}

Top positive keywords: {", ".join(pos_kw)}
Top negative keywords: {", ".join(neg_kw)}

Sample positive reviews:
{chr(10).join(f"- {r}" for r in sample_pos)}

Sample negative reviews:
{chr(10).join(f"- {r}" for r in sample_neg)}

Provide:
1. The top 3 drivers of satisfaction (what customers love)
2. The top 3 drivers of dissatisfaction (what customers hate)
3. One specific, actionable recommendation to improve NPS

Keep it concise — 150 words max. Write like a senior analyst presenting to leadership, not like a chatbot."""

    with st.spinner("Claude is analyzing the data..."):
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}]
        )
        insight = response.content[0].text

    st.markdown(f"<div class='insight-box'>{insight}</div>", unsafe_allow_html=True)

# Raw data
st.markdown("---")
with st.expander("📄 View Raw Reviews"):
    display_cols = ["rating", "sentiment_label", "sentiment", "category", "review_text"]
    st.dataframe(filtered[display_cols].head(100), use_container_width=True)
