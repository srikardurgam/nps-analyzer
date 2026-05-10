import pandas as pd
import os
import urllib.request
import gzip
import json

DATA_PATH = "reviews.csv"

# Using the small Amazon reviews dataset (Electronics, 5-core) from UCSD
# Fallback: generate realistic synthetic data if download fails
SAMPLE_CATEGORIES = [
    "Electronics", "Home & Kitchen", "Sports & Outdoors",
    "Beauty", "Books", "Clothing", "Toys & Games"
]

POSITIVE_TEMPLATES = [
    "Amazing product, works exactly as described. Very happy with my purchase.",
    "Excellent quality and fast shipping. Would definitely recommend to friends.",
    "This is exactly what I needed. Great value for the price.",
    "Outstanding product. Exceeded my expectations in every way.",
    "Love it! Works perfectly and looks great. Five stars all the way.",
    "Perfect fit and great quality. Very satisfied with this purchase.",
    "Incredible product. Easy to use and works as advertised.",
    "Best purchase I've made this year. Highly recommend.",
    "Great product, great price. Arrived quickly and well packaged.",
    "Absolutely love this. Works like a charm and easy to set up.",
    "Fantastic quality. My whole family loves it.",
    "Superb product. Instructions were clear and setup was easy.",
    "Worth every penny. Very durable and well made.",
    "Pleasantly surprised by the quality. Will buy again.",
    "Perfect product. Does exactly what it promises.",
]

NEGATIVE_TEMPLATES = [
    "Terrible quality. Broke after just one week of use. Very disappointed.",
    "Does not work as described. Complete waste of money.",
    "Poor quality product. Would not recommend to anyone.",
    "Arrived damaged and customer service was no help at all.",
    "Returned immediately. Nothing like the pictures shown.",
    "Cheap materials and poor construction. Fell apart quickly.",
    "Stopped working after two days. Very frustrating experience.",
    "Not worth the price at all. Save your money.",
    "Misleading description. Product is much smaller than advertised.",
    "Horrible experience. Defective product and slow refund process.",
    "Do not buy this. Instructions are confusing and product is flimsy.",
    "Worst purchase ever. Completely useless and cheaply made.",
    "Broke immediately. Poor craftsmanship and bad quality control.",
    "Disappointed with this product. Did not meet basic expectations.",
    "Avoid this product. It failed within days of purchase.",
]

NEUTRAL_TEMPLATES = [
    "It's okay. Does the job but nothing special.",
    "Average product. Works as described but quality could be better.",
    "Decent for the price. Not amazing but not terrible either.",
    "It works. Nothing to write home about.",
    "Acceptable quality. Met my basic needs.",
    "Fine product. Does what it says, just not very exciting.",
    "Mediocre. Expected better for the price.",
    "Gets the job done. Pretty standard product overall.",
    "Okay but not great. There are probably better options out there.",
    "Works as expected. Nothing more, nothing less.",
]

def generate_synthetic_data(n=2000):
    import random
    random.seed(42)
    rows = []
    for _ in range(n):
        cat = random.choice(SAMPLE_CATEGORIES)
        r = random.randint(1, 5)
        if r >= 4:
            text = random.choice(POSITIVE_TEMPLATES)
        elif r <= 2:
            text = random.choice(NEGATIVE_TEMPLATES)
        else:
            text = random.choice(NEUTRAL_TEMPLATES)
        rows.append({"rating": r, "category": cat, "review_text": text})
    return pd.DataFrame(rows)

def get_reviews():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)

    # Try to load a small public Amazon dataset
    try:
        url = "https://raw.githubusercontent.com/poltextlab/sentiment_analysis/main/data/amazon_reviews.csv"
        headers = {'User-Agent': 'Mozilla/5.0'}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            import io
            content = response.read()
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
            # Normalize columns
            if "reviewText" in df.columns:
                df = df.rename(columns={"reviewText": "review_text", "overall": "rating"})
            if "category" not in df.columns:
                df["category"] = "Electronics"
            df = df[["rating", "category", "review_text"]].dropna()
            df["rating"] = df["rating"].astype(int)
            df = df[df["rating"].between(1, 5)]
            df.to_csv(DATA_PATH, index=False)
            return df
    except Exception:
        pass

    # Fallback: synthetic data
    df = generate_synthetic_data(2000)
    df.to_csv(DATA_PATH, index=False)
    return df
