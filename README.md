# NPS Driver Analysis Tool

An interactive dashboard that analyzes customer reviews to surface the top drivers of satisfaction and dissatisfaction — simulating the kind of NPS driver analysis used in enterprise CX teams.

Built with Python, Streamlit, VADER sentiment analysis, and the Claude API.

## Features
- Sentiment scoring on review text using VADER NLP
- Simulated NPS calculation from star ratings
- Top keyword analysis for positive vs negative reviews
- Interactive filters by category and rating range
- AI-generated insight summary powered by Claude

## Setup

1. Clone this repo
2. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Add your API key:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and replace `your-api-key-here` with your Anthropic API key.

5. Run the app:
   ```bash
   streamlit run app.py
   ```

## Data
Uses Amazon product review data. If the public dataset is unavailable, the app falls back to realistic synthetic review data across 7 product categories.

## Stack
- Python 3.12
- Streamlit
- NLTK (VADER sentiment)
- Plotly
- Anthropic Claude API
