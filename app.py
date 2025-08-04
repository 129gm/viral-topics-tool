import streamlit as st
from datetime import datetime, timedelta
import pandas as pd
import requests
from youtube_transcript_api import YouTubeTranscriptApi
from keybert import KeyBERT
from transformers import pipeline
import re

# -----------------------------
# GLOBAL CONFIG
# -----------------------------
st.set_page_config(page_title="Viral Topics Tool", layout="wide")
st.title("🔥 Viral Topics Power Tool (1of10 Clone)")

# -----------------------------
# INPUTS
# -----------------------------
api_key = st.sidebar.text_input("🔑 Enter YouTube API Key", type="password")
days = st.sidebar.slider("Days to Search (1-30):", 1, 30, 3)
live_mode = st.sidebar.checkbox("Enable Live Mode (fetch fresh every run)", value=True)

modules = st.sidebar.multiselect(
    "Select Features:",
    [
        "Find Viral Videos",
        "Extract Keywords",
        "AI Title/Description Rewriter",
        "Thumbnail Vision Board",
        "Transcript Hook Extractor",
        "Competitor Tracker",
        "Cross-Platform Trend Scraper",
        "Content Calendar Generator"
    ],
    default=["Find Viral Videos"]
)

# -----------------------------
# SHARED UTILS
# -----------------------------
YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEO_URL = "https://www.googleapis.com/youtube/v3/videos"
YOUTUBE_CHANNEL_URL = "https://www.googleapis.com/youtube/v3/channels"

def fetch_viral_videos(api_key, keywords, days=3, max_results=5):
    start_date = (datetime.utcnow() - timedelta(days=days)).isoformat("T") + "Z"
    all_results = []
    for keyword in keywords:
        search_params = {
            "part": "snippet",
            "q": keyword,
            "type": "video",
            "order": "viewCount",
            "publishedAfter": start_date,
            "maxResults": max_results,
            "key": api_key,
        }
        response = requests.get(YOUTUBE_SEARCH_URL, params=search_params)
        data = response.json()

        if "items" not in data:
            continue

        videos = data["items"]
        video_ids = [v["id"]["videoId"] for v in videos if "videoId" in v["id"]]
        channel_ids = [v["snippet"]["channelId"] for v in videos]

        stats_params = {"part": "statistics", "id": ",".join(video_ids), "key": api_key}
        stats_data = requests.get(YOUTUBE_VIDEO_URL, params=stats_params).json()

        channel_params = {"part": "statistics", "id": ",".join(channel_ids), "key": api_key}
        channel_data = requests.get(YOUTUBE_CHANNEL_URL, params=channel_params).json()

        for v, s, c in zip(videos, stats_data["items"], channel_data["items"]):
            views = int(s["statistics"].get("viewCount", 0))
            subs = int(c["statistics"].get("subscriberCount", 0))
            title = v["snippet"]["title"]
            desc = v["snippet"]["description"]
            url = f"https://www.youtube.com/watch?v={v['id']['videoId']}"
            score = round(views / max(subs, 1), 2)
            all_results.append({
                "Keyword": keyword,
                "Title": title,
                "Description": desc,
                "URL": url,
                "Views": views,
                "Subscribers": subs,
                "OutlierScore (Views/Subs)": score
            })
    return pd.DataFrame(all_results)

def extract_keywords_from_text(text):
    kw_model = KeyBERT()
    keywords = kw_model.extract_keywords(text, top_n=8)
    return [kw for kw, _ in keywords]

def rewrite_title_with_ai(title):
    generator = pipeline("text2text-generation", model="google/flan-t5-small")
    prompt = f"Rewrite this YouTube title into 5 viral variations under 60 characters: {title}"
    return generator(prompt, max_length=64, num_return_sequences=1)[0]['generated_text']

def fetch_transcript(video_id):
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        hooks = " ".join([t["text"] for t in transcript[:5]])  # first ~15 sec
        return hooks
    except:
        return "Transcript unavailable."

def extract_video_id(url):
    match = re.search(r"v=([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None

# -----------------------------
# MAIN LOGIC
# -----------------------------
if st.sidebar.button("🚀 Run Selected Modules") and api_key:
    if "Find Viral Videos" in modules:
        st.header("📈 Viral Video Finder")
        keywords = st.text_area("Enter Keywords (comma separated):", 
                                "Affair Relationship Stories, Reddit Cheating, AITA Update").split(",")
        df = fetch_viral_videos(api_key, [k.strip() for k in keywords], days=days)
        st.dataframe(df)
        st.download_button("Download CSV", df.to_csv(index=False), "viral_videos.csv", "text/csv")

    if "Extract Keywords" in modules:
        st.header("🗝️ Keyword & Tag Extractor")
        text = st.text_area("Paste Title & Description:")
        if st.button("Extract Keywords"):
            st.write("Keywords:", extract_keywords_from_text(text))

    if "AI Title/Description Rewriter" in modules:
        st.header("✍️ AI Title Rewriter")
        title_input = st.text_input("Enter Video Title:")
        if st.button("Rewrite Title"):
            st.success(rewrite_title_with_ai(title_input))

    if "Thumbnail Vision Board" in modules:
        st.header("🎨 Thumbnail Vision Board")
        urls = st.text_area("Paste Video URLs (one per line):").splitlines()
        for url in urls:
            vid_id = extract_video_id(url)
            if vid_id:
                thumb_url = f"https://img.youtube.com/vi/{vid_id}/hqdefault.jpg"
                st.image(thumb_url, caption=url, width=300)

    if "Transcript Hook Extractor" in modules:
        st.header("🎤 Transcript Hook Extractor")
        video_url = st.text_input("Enter Video URL for Hook Extraction:")
        if st.button("Extract Hook"):
            vid_id = extract_video_id(video_url)
            if vid_id:
                st.info(fetch_transcript(vid_id))

    if "Competitor Tracker" in modules:
        st.header("👥 Competitor Channel Tracker")
        st.info("Future Module: Will track live competitor uploads (views/hour alerts).")

    if "Cross-Platform Trend Scraper" in modules:
        st.header("🌐 Cross-Platform Trend Scraper")
        st.info("Future Module: Will pull Reddit, Twitter, TikTok trends live.")

    if "Content Calendar Generator" in modules:
        st.header("📅 Content Calendar Generator")
        st.info("Future Module: Auto-generate 7-day plan with hooks & titles.")

else:
    st.warning("👈 Enter API key & select modules to run.")