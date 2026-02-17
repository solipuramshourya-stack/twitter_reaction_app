import os
import re
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from newspaper import Article
from openai import OpenAI

# =========================
# ENV SETUP
# =========================
load_dotenv()

def get_openai_key():
    return os.getenv("OPENAI_API_KEY")

def get_openai_model():
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")

def have_openai_key():
    return bool(get_openai_key())

# =========================
# JSON SAFETY HELPERS
# =========================
def safe_json_loads(raw: str):
    """Robust JSON loader for LLM outputs."""
    if raw is None:
        raise ValueError("Model returned None for message.content")
    s = raw.strip()
    if not s:
        raise ValueError("Model returned empty content (''), cannot parse JSON.")

    # Handle ```json ... ``` fences
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()

    # If there's extra text, attempt to extract the first JSON object
    if not s.startswith("{"):
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            s = m.group(0)

    return json.loads(s)

# =========================
# TWEET CORPUS (STRATIFIED)
# =========================
def build_tweet_corpus(df: pd.DataFrame, max_items=450, seed=42) -> str:
    """
    Builds a defensible 'all tweets' corpus by combining:
    - Top engagement tweets
    - Most recent tweets
    - Random sample from the full set
    Then dedupes and truncates to fit LLM limits.
    """
    texts = df["text"].astype(str)

    top = df.sort_values("engagement_rate", ascending=False, na_position="last") \
            .head(min(200, len(df)))["text"].astype(str)

    recent = df.sort_values("created_at", ascending=False, na_position="last") \
              .head(min(200, len(df)))["text"].astype(str)

    rand = texts.sample(min(200, len(df)), random_state=seed)

    combined = pd.concat([top, recent, rand]).drop_duplicates().tolist()
    combined = combined[:max_items]

    return "\n".join([f"- {t[:240]}" for t in combined])

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Shourya Strategic Tweet Engine",
    page_icon="🧠",
    layout="wide"
)

st.title("Shourya Strategic Tweet Engine")
st.caption("Upload a tweet history CSV and analyze strategy, sponsorship fit, and reactive content.")

# =========================
# CSV UPLOAD
# =========================
with st.sidebar:
    st.subheader("Upload Tweet CSV")
    csv_file = st.file_uploader("Upload CSV", type=["csv"])
    st.caption("Expected columns: text, created_at, favorite_count, view_count")

if not csv_file:
    st.info("Upload a CSV to begin.")
    st.stop()

df = pd.read_csv(csv_file)

# =========================
# DATA VALIDATION / CLEANING
# =========================
required = ["text", "created_at", "favorite_count", "view_count"]
for col in required:
    if col not in df.columns:
        st.error(f"Missing column: {col}")
        st.stop()

df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
df["favorite_count"] = pd.to_numeric(df["favorite_count"], errors="coerce").fillna(0)
df["view_count"] = pd.to_numeric(df["view_count"], errors="coerce").fillna(0)
df["engagement_rate"] = np.where(df["view_count"] > 0, df["favorite_count"] / df["view_count"], 0)

df["day"] = df["created_at"].dt.day_name()
df["hour"] = df["created_at"].dt.hour

# =========================
# TABS
# =========================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1) The Leaderboard",
    "2) The Activity Heatmap",
    "3) Topic Modeler",
    "4) Brand Compatibility Agent",
    "5) The News Reactor"
])

# =========================
# TAB 1: LEADERBOARD
# =========================
with tab1:
    st.subheader("Leaderboard (ranked by Engagement Rate = Favorites / Views)")

    leaderboard = df.sort_values("engagement_rate", ascending=False, na_position="last").copy()
    leaderboard["engagement_rate_pct"] = (leaderboard["engagement_rate"] * 100).round(2)

    display_df = leaderboard[[
    "created_at",
    "text",
    "favorite_count",
    "view_count",
    "engagement_rate_pct"
]].rename(columns={
    "created_at": "Date",
    "text": "Tweet",
    "favorite_count": "Likes",
    "view_count": "Views",
    "engagement_rate_pct": "Engagement Rate (%)"
})

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


# =========================
# TAB 2: HEATMAP
# =========================
with tab2:
    st.subheader("Posting Activity Heatmap")

    heat = df.groupby(["day", "hour"]).size().reset_index(name="count")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    pivot = heat.pivot(index="day", columns="hour", values="count").reindex(day_order).fillna(0)
    pivot = pivot.reindex(columns=list(range(24)), fill_value=0)  # enforce 0..23

    fig = px.imshow(
        pivot,
        labels=dict(x="Hour", y="Day", color="Tweets"),
        aspect="auto"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Top Posting Windows")

    top_windows = (
        heat.sort_values("count", ascending=False)
            .head(12)
            .reset_index(drop=True)
    )

    top_windows_display = top_windows.copy()
    top_windows_display["window"] = top_windows_display.apply(
        lambda r: f"{r['day']} @ {int(r['hour']):02d}:00", axis=1
    )
    top_windows_display = top_windows_display[["window", "count"]].rename(
        columns={"window": "Day + Hour Window", "count": "Tweets"}
    )

    st.dataframe(top_windows_display, use_container_width=True, hide_index=True)

# =========================
# LOCAL TOPIC MODEL FALLBACK
# =========================
def topic_model_local(texts, n_topics=5):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(texts)
    nmf = NMF(n_components=n_topics, random_state=42)
    nmf.fit(X)

    terms = np.array(vectorizer.get_feature_names_out())
    topics = []

    for i in range(n_topics):
        top_idx = np.argsort(nmf.components_[i])[::-1][:8]
        words = terms[top_idx]
        topics.append({
            "Topic Name": words[0].title(),
            "Description": "Common terms: " + ", ".join(words)
        })

    return pd.DataFrame(topics)

# =========================
# TAB 3: TOPIC MODELER
# =========================
with tab3:
    st.subheader("Top 5 Core Content Pillars")

    texts = df["text"].astype(str).tolist()

    if have_openai_key():
        client = OpenAI(api_key=get_openai_key())
        sample = build_tweet_corpus(df)

        prompt = f"""
Analyze these tweets and extract the top 5 content pillars.

Return ONLY valid JSON with exactly this shape:
{{
  "pillars": [
    {{"topic_name": "...", "description": "..."}}
  ]
}}

Tweets:
{sample}
"""

        try:
            response = client.chat.completions.create(
                model=get_openai_model(),
                messages=[
                    {"role": "system", "content": "You are a digital strategy consultant. Return strict JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=600,
                response_format={"type": "json_object"},
            )

            raw = response.choices[0].message.content
            result = safe_json_loads(raw)

            if "pillars" not in result or not isinstance(result["pillars"], list):
                raise ValueError("JSON missing 'pillars' list.")

            pillars = pd.DataFrame(result["pillars"]).rename(
                columns={"topic_name": "Topic Name", "description": "Description"}
            )

            # Ensure exactly 5 rows if model returned more/less
            pillars = pillars.head(5)

        except Exception as e:
            st.error(f"Topic modeling (OpenAI) failed: {e}")
            st.info("Falling back to local topic modeling.")
            pillars = topic_model_local(texts)

    else:
        st.info("No OpenAI key found. Using local topic modeling fallback.")
        pillars = topic_model_local(texts)

    st.dataframe(pillars, use_container_width=True, hide_index=True)

    st.markdown("### Pillar Details")
    for _, row in pillars.iterrows():
        with st.expander(str(row["Topic Name"])):
            st.write(row["Description"])

# =========================
# TAB 4: BRAND AGENT
# =========================
with tab4:
    st.subheader("Brand Compatibility Agent")
    st.caption("Type a brand name. The agent returns a compatibility score (0–100) and strategic reasoning.")

    brand = st.text_input("Brand name", placeholder="e.g., Nike, Yale University, Patagonia")
    run_brand = st.button("Score Compatibility", type="primary")

    if run_brand and brand:
        if have_openai_key():
            with st.spinner("Scoring sponsorship compatibility…"):
                client = OpenAI(api_key=get_openai_key())
                sample = build_tweet_corpus(df)

                prompt = f"""
Brand: {brand}

Evaluate how compatible this Twitter/X account is for sponsorship with the brand based on tweet history.

Return ONLY valid JSON with exactly this shape:
{{
  "compatibility_score": 0,
  "reasoning": "..."
}}

Rules:
- compatibility_score must be an integer from 0 to 100.
- reasoning must be ONE tight paragraph referencing themes/tone/audience signals + any risks.

Tweet history:
{sample}
"""

                try:
                    resp = client.chat.completions.create(
                        model=get_openai_model(),
                        messages=[
                            {"role": "system", "content": "You are a senior brand strategy consultant. Output strict JSON."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0.3,
                        max_tokens=600,
                        response_format={"type": "json_object"},
                    )

                    raw = resp.choices[0].message.content

                    result = safe_json_loads(raw)
                    score = int(result.get("compatibility_score", 50))
                    score = max(0, min(100, score))
                    reasoning = result.get("reasoning", "No reasoning returned.")

                except Exception as e:
                    st.error(f"Brand agent failed: {e}")
                    score = 50
                    reasoning = "Failed to score due to an API/JSON error."
        else:
            score = 50
            reasoning = "No OpenAI key detected. Add OPENAI_API_KEY in your .env to enable AI scoring."

        c1, c2 = st.columns([1, 3])
        with c1:
            st.metric("Compatibility Score", f"{score}%")
        with c2:
            st.write(reasoning)

    elif brand and not run_brand:
        st.info("Click **Score Compatibility** to run the brand agent.")

# =========================
# TAB 5: NEWS REACTOR (V2 UX)
# =========================
with tab5:
    st.subheader("📰 News → Tweet Generator")
    st.caption("Turn breaking news into a tweet in this account’s voice.")

    mode = st.radio(
        "Choose input method:",
        ["Use article URL", "Paste article text"],
        horizontal=True
    )

    article_text = None
    url = ""
    pasted_text = ""

    if mode == "Use article URL":
        url = st.text_input("News article URL", placeholder="https://www.reuters.com/...")
    else:
        pasted_text = st.text_area(
            "Paste article text",
            height=220,
            placeholder="Paste the article content here…"
        )

    generate = st.button("⚡ Generate Reactive Tweet", type="primary")

    if generate:
        if not have_openai_key():
            st.error("OpenAI key not found. Add OPENAI_API_KEY to your .env.")
            st.stop()

        with st.spinner("Reading article and writing tweet…"):

            # ---------- GET ARTICLE ----------
            if mode == "Use article URL":
                if not url.strip():
                    st.warning("Please enter a news article URL.")
                    st.stop()

                try:
                    article = Article(url.strip())
                    article.download()
                    article.parse()
                    article_text = article.text.strip()

                    if not article_text:
                        st.error("Could not extract text from this URL. Try pasting the article manually.")
                        st.stop()

                except Exception as e:
                    st.error("Scraping failed. Try pasting the article text instead.")
                    st.caption(str(e))
                    st.stop()
            else:
                if not pasted_text.strip():
                    st.warning("Please paste article text.")
                    st.stop()
                article_text = pasted_text.strip()

            # Limit article length
            article_text = article_text[:3500]

            # ---------- BUILD VOICE SAMPLE ----------
            voice_sample = build_tweet_corpus(df, max_items=350)

            # ---------- PROMPT ----------
            prompt = f"""
You are writing a reactive tweet in THIS account’s voice.

Account tweet history (voice reference):
{voice_sample}

News article:
{article_text}

Write ONE tweet that:
- reacts to the news
- matches tone/style of the account
- is concise (<= 260 characters)
- does NOT mention "as an AI"

Return ONLY the tweet text.
"""

            client = OpenAI(api_key=get_openai_key())
            resp = client.chat.completions.create(
                model=get_openai_model(),
                messages=[
                    {"role": "system", "content": "You write tweets in a specific brand voice."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=220,
            )

            tweet = (resp.choices[0].message.content or "").strip()

        st.markdown("### 🐦 Generated Tweet")

        st.markdown("""
        <style>
          .tweet-card{
            border: 1px solid rgba(255,255,255,0.15);
            border-radius: 16px;
            padding: 16px 18px;
            max-width: 720px;
            background: linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
          }
          .tweet-head{ display:flex; gap:12px; align-items:center; margin-bottom:10px; }
          .avatar{
            width:42px; height:42px; border-radius:50%;
            background:#1DA1F2;
            display:flex; align-items:center; justify-content:center;
            font-weight:700; color:white;
          }
          .name{ font-weight:700; }
          .handle{ color: rgba(255,255,255,0.55); margin-left:6px; }
          .tweet-text{ font-size:1.05rem; line-height:1.55; white-space:pre-wrap; }
        </style>
        """, unsafe_allow_html=True)

        if tweet:
            st.markdown(f"""
            <div class="tweet-card">
              <div class="tweet-head">
                <div class="avatar">AI</div>
                <div>
                  <div><span class="name">Your Account</span><span class="handle">@yourhandle · now</span></div>
                </div>
              </div>
              <div class="tweet-text">{tweet}</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.error("Model returned an empty tweet. Try again.")
    else:
        st.info("Add a URL or paste article text, then click **Generate Reactive Tweet**.")
