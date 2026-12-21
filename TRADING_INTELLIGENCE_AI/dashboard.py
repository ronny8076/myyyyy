import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import pandas as pd
import html
import textwrap
from datetime import datetime

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None
import os
import time
import sqlite3
import json
import uuid
import re
import asyncio
import tempfile
from pathlib import Path

from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent
from agents.risk_agent import risk_agent
from agents.news_agent import news_agent
from analysis_engine.master_analysis import run_full_analysis
from analysis_engine.important_zone_visualizer import create_important_zone_chart


# =========================================================
# GEMINI TRADING ASSISTANT - CORE HELPERS
# =========================================================

ASSISTANT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assistant_history.db")


def assistant_db_connection():
    """SQLite-backed chat archive. Keeps conversations across Streamlit reruns."""
    connection = sqlite3.connect(ASSISTANT_DB_PATH, timeout=15)
    connection.execute("""CREATE TABLE IF NOT EXISTS assistant_chats (
        session_id TEXT NOT NULL, chat_id TEXT NOT NULL, title TEXT NOT NULL,
        messages TEXT NOT NULL, updated_at TEXT NOT NULL,
        PRIMARY KEY (session_id, chat_id)
    )""")
    connection.commit()
    return connection


def save_assistant_chat():
    session_id = st.session_state.get("assistant_session_id")
    chat_id = st.session_state.get("assistant_chat_id")
    messages = st.session_state.get("assistant_history", [])
    if not session_id or not chat_id or not messages:
        return
    first_user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "New conversation")
    title = " ".join(str(first_user).split())[:64] or "New conversation"
    connection = assistant_db_connection()
    try:
        connection.execute(
            "INSERT INTO assistant_chats(session_id,chat_id,title,messages,updated_at) VALUES(?,?,?,?,?) "
            "ON CONFLICT(session_id,chat_id) DO UPDATE SET title=excluded.title,messages=excluded.messages,updated_at=excluded.updated_at",
            (session_id, chat_id, title, json.dumps(messages, ensure_ascii=False), datetime.now().isoformat(timespec="seconds"))
        )
        connection.commit()
    finally:
        connection.close()


def list_assistant_chats():
    session_id = st.session_state.get("assistant_session_id")
    if not session_id:
        return []
    connection = assistant_db_connection()
    try:
        return connection.execute(
            "SELECT chat_id,title,updated_at FROM assistant_chats WHERE session_id=? ORDER BY updated_at DESC LIMIT 30",
            (session_id,)
        ).fetchall()
    finally:
        connection.close()


def load_assistant_chat(chat_id):
    session_id = st.session_state.get("assistant_session_id")
    connection = assistant_db_connection()
    try:
        row = connection.execute(
            "SELECT messages FROM assistant_chats WHERE session_id=? AND chat_id=?",
            (session_id, chat_id)
        ).fetchone()
    finally:
        connection.close()
    if row:
        st.session_state.assistant_chat_id = chat_id
        st.session_state.assistant_history = json.loads(row[0])


def get_gemini_api_key():
    """Read the Gemini key from Streamlit Secrets or environment."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def compact_context_value(value, limit=1800):
    """Convert dashboard objects into compact, prompt-safe text."""
    try:
        if isinstance(value, pd.DataFrame):
            if value.empty:
                return "No rows available"
            return value.tail(5).to_string(max_cols=12, max_rows=5)[:limit]
        if isinstance(value, dict):
            return str(value)[:limit]
        if isinstance(value, (list, tuple)):
            return str(value[-8:])[:limit]
        return str(value)[:limit]
    except Exception:
        return "Context unavailable"


def build_trading_context():
    """Build context from the dashboard's already-loaded market/news agents."""
    chunks = []
    dashboard_results = globals().get("results", {}) or {}
    if dashboard_results:
        for market, item in list(dashboard_results.items())[:8]:
            chunks.append(f"\nMARKET: {market}")
            for key in ("technical", "risk", "smc", "news"):
                if key in item:
                    chunks.append(f"{key.upper()}: {compact_context_value(item[key])}")
            raw = item.get("data")
            if isinstance(raw, pd.DataFrame):
                chunks.append("RECENT PRICE DATA:\n" + compact_context_value(raw, 2200))
    else:
        chunks.append("Dashboard market data has not been loaded yet.")
    updated = st.session_state.get("updated")
    if updated:
        chunks.append(f"Last dashboard data sync: {updated}")
    return "\n".join(chunks)[:14000]


def ask_gemini(user_prompt, surface="full"):
    """Ask Gemini with recent chat history and current dashboard context."""
    api_key = get_gemini_api_key()
    if not api_key:
        return ("Gemini API key configure nahi hai. Streamlit Cloud ke **Settings → Secrets** "
                "mein `GEMINI_API_KEY = \"your_key\"` add karo. Local run ke liye `.streamlit/secrets.toml` use karo.")
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        history = st.session_state.get("assistant_history", [])[-10:]
        transcript = []
        for item in history:
            transcript.append(f"{item['role'].upper()}: {item['content']}")
        transcript.append(f"USER: {user_prompt}")
        system_instruction = """
You are Trading Intelligence AI, an educational market-research assistant inside a Streamlit dashboard.
Reply in simple Hinglish (Hindi + English), concise but useful. Explain technical terms simply.
Use the supplied dashboard context when relevant. Never invent live prices, news, indicators, or data.
If required data is missing or stale, say so clearly. Separate observed facts from interpretation and uncertainty.
You may explain EUR/USD, GBP/JPY, XAU/USD, macro news, technical analysis, SMC concepts and risk calculations.
Do not promise profits or give guaranteed BUY/SELL calls. Do not place trades or claim to connect to a broker.
For market direction, present bullish/bearish factors, invalidation/uncertainty and risk considerations rather than certainty.
This is educational research, not personalized financial advice. Never request API keys, passwords or broker credentials.
""".strip()
        prompt = (
            "CURRENT DASHBOARD CONTEXT:\n" + build_trading_context() +
            "\n\nRECENT CONVERSATION:\n" + "\n".join(transcript) +
            "\n\nRespond to the latest USER message."
        )
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.35,
                max_output_tokens=1200
            )
        )
        answer = (getattr(response, "text", None) or "Gemini ne empty response diya.").strip()

        # Create a short, useful spoken briefing instead of reading the full answer aloud.
        # Keep the full written answer unchanged in chat history.
        speech_summary = ""
        try:
            speech_response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=(
                    "Convert the assistant's answer below into a concise spoken briefing in simple Hinglish. "
                    "Do NOT read or paraphrase every paragraph. Keep only the 2-4 most important points, "
                    "normally 35-65 words and no more than 75 words. Start with the main takeaway. "
                    "For market/news analysis include only the key event or signal, its likely implication, "
                    "and the main uncertainty/risk if relevant. Mention numbers only when important. "
                    "Remove greetings, headings, markdown, repeated context and filler. "
                    "Never turn uncertainty into a guaranteed prediction or a direct trade instruction. "
                    "If the answer is an error/configuration message, explain only the essential next step.\n\n"
                    "ANSWER:\n" + answer[:9000]
                ),
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=180
                )
            )
            speech_summary = (getattr(speech_response, "text", None) or "").strip()
        except Exception:
            speech_summary = ""

        if not speech_summary:
            # Safe fallback: first few meaningful sentences, capped for short playback.
            plain = re.sub(r"[`*_>#]", "", answer)
            sentences = re.split(r"(?<=[.!?।])\s+", plain)
            speech_summary = " ".join(x.strip() for x in sentences if x.strip())[:650]

        st.session_state.assistant_history.append({"role": "user", "content": user_prompt})
        st.session_state.assistant_history.append({
            "role": "assistant", "content": answer,
            "speech_summary": speech_summary
        })
        st.session_state.assistant_history = st.session_state.assistant_history[-24:]
        return answer
    except ImportError:
        return "`google-genai` package missing hai. `requirements.txt` mein `google-genai` add karke redeploy karo."
    except Exception as error:
        return f"Gemini connection error: {error}"


def make_fallback_speech_brief(answer, max_words=65):
    """Extract a short spoken takeaway when Gemini summary is unavailable."""
    plain = re.sub(r"[`*_>#]", "", str(answer))
    plain = re.sub(r"\s+", " ", plain).strip()
    sentences = re.split(r"(?<=[.!?।])\s+", plain)
    selected = " ".join(x.strip() for x in sentences if x.strip())
    words = selected.split()
    return " ".join(words[:max_words])


def generate_neural_audio(text, voice_style="Auto"):
    """Generate natural neural Hindi/Hinglish speech using Microsoft Edge TTS."""
    try:
        import edge_tts
    except ImportError:
        return None, "Natural voice package missing. requirements.txt mein edge-tts add karo."

    voice_map = {
        "Female": "hi-IN-SwaraNeural",
        "Male": "hi-IN-MadhurNeural",
        "Auto": "hi-IN-SwaraNeural"
    }
    voice = voice_map.get(voice_style, voice_map["Auto"])
    clean_text = re.sub(r"[*_`#]+", "", str(text)).strip()
    clean_text = re.sub(r"\s+", " ", clean_text)
    if not clean_text:
        return None, "Speak karne ke liye text nahi mila."

    async def _create(path):
        communicate = edge_tts.Communicate(
            clean_text[:3500], voice=voice, rate="-5%", pitch="+0Hz", volume="+0%"
        )
        await communicate.save(path)

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            temp_path = tmp.name
        try:
            asyncio.run(_create(temp_path))
        except RuntimeError:
            # Streamlit environments may already have an event loop.
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_create(temp_path))
            finally:
                loop.close()
        audio = Path(temp_path).read_bytes()
        return audio, None
    except Exception as exc:
        return None, f"Neural voice generate nahi ho payi: {exc}"
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def render_voice_player(text, key="voice_player", label="▶ सुनें"):
    """Generate audio only after click and cache it in session state for reruns."""
    audio_key = f"{key}_audio"
    error_key = f"{key}_error"
    voice_style = st.session_state.get("assistant_voice_style", "Auto")
    if st.button(label, key=f"{key}_button", use_container_width=False):
        with st.spinner("Natural AI voice prepare ho rahi hai..."):
            audio, error = generate_neural_audio(text, voice_style)
        if audio:
            st.session_state[audio_key] = audio
            st.session_state.pop(error_key, None)
        else:
            st.session_state[error_key] = error or "Audio unavailable"
    if st.session_state.get(audio_key):
        st.audio(st.session_state[audio_key], format="audio/mp3")
    if st.session_state.get(error_key):
        st.caption(st.session_state[error_key])


def summarize_news_brief(market, headline, description, bias, impact, event, source, published, reasons):
    """Create a short, fact-grounded Hinglish news briefing with Gemini."""
    api_key = get_gemini_api_key()
    if not api_key:
        return (
            f"{headline}. {description or 'Feed mein sirf headline available hai.'} "
            f"News tag {bias.lower()} hai aur impact {impact.lower()} mark hua hai. "
            "Ye headline-based signal hai, confirmed price direction nahi."
        )
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        prompt = f"""Is market news ka short voice briefing simple conversational Hinglish mein banao.
Market: {market}
Headline: {headline}
Available description: {description or 'Not provided'}
Feed bias tag: {bias}
Impact tag: {impact}
Event: {event}
Source/date: {source} / {published}
Agent reasons: {reasons}
Rules: 35-60 words, natural spoken language, only 2-3 important points. Start with what happened, then explain why it may matter for this market, then mention uncertainty/what to watch. If only headline is available, clearly say detail limited hai. Do not invent missing facts, do not claim article was fully read, do not give guaranteed direction or trade instruction. No headings, markdown, greetings or filler."""
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite", contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=130)
        )
        return (getattr(response, "text", None) or "").strip() or (
            f"{headline}. {description or 'Detailed article text available nahi hai.'} "
            f"Feed bias {bias}; impact {impact}. Market reaction confirm nahi hai."
        )
    except Exception:
        return (
            f"{headline}. {description or 'Feed mein sirf headline available hai.'} "
            f"Feed bias {bias}; impact {impact}. Isse price direction confirm nahi hoti."
        )

def render_assistant_messages(limit=12):
    history = st.session_state.get("assistant_history", [])[-limit:]
    for index, message in enumerate(history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                spoken_brief = message.get("speech_summary") or make_fallback_speech_brief(message["content"])
                st.caption("Voice mein full reply nahi, sirf main takeaway aur zaroori points sunaye jayenge.")
                render_voice_player(spoken_brief, key=f"assistant_speech_{index}", label="🔊 Short AI briefing suno")


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Trading Intelligence AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROFESSIONAL DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#070b14;--panel:#0d1524;--panel2:#111d30;--line:#1d2b42;--muted:#8293ad;--text:#e8eef8;--cyan:#56d7e8;--blue:#5795ff;--green:#36d399;--red:#fb7185;--amber:#f5bd55;}
html,body,[class*="css"]{font-family:'Manrope',sans-serif;}
.stApp{background:radial-gradient(ellipse at 12% 0%,rgba(31,78,130,.20),transparent 34%),radial-gradient(ellipse at 90% 8%,rgba(20,112,116,.12),transparent 28%),var(--bg);color:var(--text);}
[data-testid="stHeader"]{background:rgba(7,11,20,.72);backdrop-filter:blur(14px);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c1422 0%,#09111d 100%);border-right:1px solid #1b2a40;}
[data-testid="stSidebar"]>div:first-child{padding-top:1.25rem;}
.block-container{max-width:1800px!important;width:100%;padding:1.35rem clamp(1rem,2.2vw,2.2rem) 3rem!important;margin-left:auto!important;margin-right:auto!important;box-sizing:border-box!important;}
/* Stable vertical rhythm: avoid spacing jumps after Streamlit reruns. */
.block-container > div{gap:1rem!important;}
[data-testid="stMainBlockContainer"]{padding-top:0!important;}
@media(max-width:900px){.block-container{padding:1rem .85rem 2.5rem!important;}}
@media(max-width:640px){.block-container{padding:.8rem .65rem 2rem!important;}}
h1,h2,h3,h4{color:#f3f7ff!important;letter-spacing:-.7px;font-weight:800!important;}
p,label,span{color:#aab9ce;}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(19,34,55,.96),rgba(12,22,37,.96));border:1px solid #243650;padding:17px 18px;border-radius:15px;box-shadow:0 10px 28px rgba(0,0,0,.14);transition:transform .18s ease,border-color .18s ease;}
[data-testid="stMetric"]:hover{transform:translateY(-2px);border-color:#3c648a;}
[data-testid="stMetricLabel"]{color:#8fa4c0!important;font-size:.78rem!important;font-weight:700!important;letter-spacing:.04em;}
[data-testid="stMetricValue"]{color:#f4f8ff!important;font-family:'DM Mono',monospace;font-size:1.55rem!important;}
[data-testid="stMetricDelta"]{font-size:.76rem!important;}
.stButton button,.stDownloadButton button{background:linear-gradient(110deg,#1768aa,#167f9b);color:#fff;border:1px solid #348bb8;border-radius:10px;font-weight:800;min-height:42px;transition:all .18s ease;}
.stButton button:hover,.stDownloadButton button:hover{background:linear-gradient(110deg,#2185cf,#159bad);border-color:#69c9e2;transform:translateY(-1px);}
.stSelectbox div[data-baseweb="select"]>div,.stMultiSelect div[data-baseweb="select"]>div,.stTextInput input,.stNumberInput input{background:#101d30;border-color:#2a3c56;color:#e8eef8;border-radius:9px;}
.stSlider [data-baseweb="slider"]{padding-top:.6rem;}
div[data-testid="stTabs"] button{color:#91a4bf;font-weight:700;}
button[role="tab"][aria-selected="true"]{color:#66d9e8!important;border-bottom-color:#56d7e8!important;}
hr{border-color:#22334b!important;}
[data-testid="stExpander"]{background:rgba(14,25,42,.78);border:1px solid #243650;border-radius:13px;}
[data-testid="stDataFrame"], [data-testid="stTable"]{border:1px solid #233650;border-radius:12px;overflow:hidden;}
.terminal-header{position:relative;overflow:hidden;background:linear-gradient(115deg,rgba(17,39,67,.98),rgba(10,27,43,.96) 58%,rgba(12,47,57,.92));border:1px solid #294762;border-radius:20px;padding:27px 30px;margin-bottom:22px;box-shadow:0 18px 50px rgba(0,0,0,.2);}
.terminal-header:after{content:'';position:absolute;width:360px;height:360px;right:-100px;top:-210px;border:1px solid rgba(86,215,232,.17);border-radius:50%;box-shadow:0 0 0 35px rgba(86,215,232,.025),0 0 0 75px rgba(86,215,232,.02);}
.terminal-header h1{font-size:clamp(1.55rem,3vw,2.35rem)!important;letter-spacing:-1.5px!important;margin:7px 0 4px!important;}
.terminal-subtitle{color:#91a8c4;font-size:13px;letter-spacing:.03em;}
.section-label{color:#6f8ba9;font-family:'DM Mono',monospace;font-size:10px;font-weight:700;letter-spacing:1.8px;text-transform:uppercase;}
.status-online{color:#46dfaa;font-family:'DM Mono',monospace;font-size:11px;font-weight:700;letter-spacing:1px;}
.zone-card,.intel-card{background:linear-gradient(145deg,#122139,#0d192a);border:1px solid #273d59;padding:16px;border-radius:14px;margin-bottom:10px;}
.intel-card{min-height:112px;}
.intel-kicker{font-family:'DM Mono',monospace;color:#7992b1;font-size:10px;letter-spacing:1.3px;text-transform:uppercase;}
.intel-value{font-family:'DM Mono',monospace;color:#f2f7ff;font-size:22px;font-weight:700;margin-top:8px;}
.intel-sub{font-size:11px;color:#8298b4;margin-top:4px;}
.pulse-dot{display:inline-block;width:7px;height:7px;background:#39d99b;border-radius:50%;box-shadow:0 0 12px #39d99b;margin-right:7px;}
.footer{color:#627792;font-family:'DM Mono',monospace;font-size:10px;text-align:center;padding:22px 8px;letter-spacing:1px;line-height:1.9;}
[data-testid="stAlert"]{border-radius:12px;}
/* PREMIUM MOTION LAYER */
.stApp:before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.17;background-image:linear-gradient(rgba(74,139,190,.12) 1px,transparent 1px),linear-gradient(90deg,rgba(74,139,190,.12) 1px,transparent 1px);background-size:54px 54px;mask-image:linear-gradient(to bottom,black,transparent 78%);}
.block-container{position:relative;z-index:auto;transform:none!important;animation:none!important;}
@keyframes pageEnter{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
@keyframes glowPulse{0%,100%{box-shadow:0 0 0 rgba(86,215,232,0)}50%{box-shadow:0 0 24px rgba(86,215,232,.13)}}
@keyframes shimmer{0%{background-position:-500px 0}100%{background-position:500px 0}}
@keyframes tickerGlow{0%,100%{text-shadow:0 0 5px rgba(54,211,153,.2)}50%{text-shadow:0 0 14px rgba(54,211,153,.8)}}
.terminal-header{animation:glowPulse 6s ease-in-out infinite;}
.terminal-header:before{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(110deg,transparent 20%,rgba(255,255,255,.035) 48%,transparent 70%);background-size:500px 100%;animation:shimmer 9s linear infinite;}
[data-testid="stMetric"],.zone-card,.intel-card,[data-testid="stExpander"]{transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease;}
[data-testid="stMetric"]:hover,.zone-card:hover,.intel-card:hover{transform:translateY(-4px);border-color:#56d7e8;box-shadow:0 12px 34px rgba(0,0,0,.24),0 0 18px rgba(86,215,232,.08);}
.stButton button,.stDownloadButton button{box-shadow:0 5px 18px rgba(22,119,180,.16);position:relative;overflow:hidden;}
.stButton button:after,.stDownloadButton button:after{content:"";position:absolute;inset:0;transform:translateX(-120%);background:linear-gradient(100deg,transparent,rgba(255,255,255,.16),transparent);transition:transform .55s ease;}
.stButton button:hover:after,.stDownloadButton button:hover:after{transform:translateX(120%);}
.pulse-dot{animation:tickerGlow 2s ease-in-out infinite;}
[data-testid="stSidebar"]{box-shadow:12px 0 40px rgba(0,0,0,.12);}
::-webkit-scrollbar{width:8px;height:8px}::-webkit-scrollbar-track{background:#08111e}::-webkit-scrollbar-thumb{background:#29415f;border-radius:10px}::-webkit-scrollbar-thumb:hover{background:#3d7195}
div[data-testid="stTabs"] button{transition:all .2s ease;border-radius:8px 8px 0 0;}
div[data-testid="stTabs"] button:hover{background:rgba(86,215,232,.07);color:#dffaff;}
.market-ticker{display:flex;gap:26px;overflow:hidden;white-space:nowrap;background:rgba(10,22,37,.82);border:1px solid #1c344d;border-radius:12px;padding:11px 16px;margin:0 0 18px;font:11px 'DM Mono',monospace;color:#9bb1cb;}
.ticker-item{display:inline-flex;gap:8px;align-items:center}.ticker-up{color:#36d399}.ticker-down{color:#fb7185}.ticker-neutral{color:#f5bd55}
.hero-chip{display:inline-block;border:1px solid rgba(86,215,232,.25);background:rgba(86,215,232,.08);color:#83e6f0;padding:5px 9px;border-radius:999px;font:10px 'DM Mono',monospace;letter-spacing:1px;margin:4px 5px 4px 0;}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
@media(max-width:900px){.block-container{padding:1rem .8rem 2rem}.terminal-header{padding:21px 18px}.terminal-header:after{opacity:.4}}

/* NEXUS ULTRA VISUAL FX */
.stApp{background-image:radial-gradient(ellipse at 12% 8%,rgba(28,113,184,.19),transparent 34%),radial-gradient(ellipse at 88% 20%,rgba(20,184,166,.12),transparent 29%),radial-gradient(ellipse at 52% 100%,rgba(109,40,217,.10),transparent 36%),linear-gradient(135deg,#050914,#081323 52%,#060b16);background-attachment:fixed;}
@keyframes nexusEnter{from{opacity:0;transform:translateY(14px);filter:blur(2px)}to{opacity:1;transform:translateY(0);filter:blur(0)}}
@keyframes borderFlow{0%{background-position:0% 50%}100%{background-position:200% 50%}}
@keyframes glowBreath{0%,100%{box-shadow:0 0 0 rgba(56,189,248,0)}50%{box-shadow:0 0 26px rgba(56,189,248,.13)}}
@keyframes tickerScroll{0%{transform:translateX(0)}100%{transform:translateX(-22%)}}
.block-container{animation:none!important;transform:none!important;filter:none!important;}
.terminal-header{border:1px solid transparent;background:linear-gradient(120deg,rgba(12,29,53,.98),rgba(8,35,49,.96),rgba(24,23,57,.95)) padding-box,linear-gradient(100deg,rgba(86,215,232,.65),rgba(87,149,255,.22),rgba(54,211,153,.5),rgba(86,215,232,.65)) border-box;background-size:auto,220% 100%;animation:borderFlow 13s linear infinite,glowBreath 7s ease-in-out infinite;box-shadow:0 24px 65px rgba(0,0,0,.32),inset 0 1px 0 rgba(255,255,255,.07)}
[data-testid="stMetric"]{backdrop-filter:blur(14px);background:linear-gradient(145deg,rgba(19,39,64,.91),rgba(9,20,36,.94));border-color:rgba(88,145,190,.33);box-shadow:0 13px 34px rgba(0,0,0,.20),inset 0 1px 0 rgba(255,255,255,.04)}
[data-testid="stMetric"]:hover{transform:translateY(-5px) scale(1.012);border-color:rgba(86,215,232,.72);box-shadow:0 20px 44px rgba(0,0,0,.28),0 0 26px rgba(56,189,248,.12)}
[data-testid="stPlotlyChart"]{border:1px solid rgba(74,139,190,.30);border-radius:16px;background:rgba(9,20,35,.52);box-shadow:0 16px 38px rgba(0,0,0,.17);padding:4px}
[data-testid="stSidebar"] [role="radiogroup"] label{border:1px solid transparent;border-radius:10px;padding:7px 10px;transition:all .2s ease}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(56,189,248,.09);border-color:rgba(56,189,248,.23);transform:translateX(3px)}
.stButton button,.stDownloadButton button,[data-testid="stFormSubmitButton"] button{box-shadow:0 7px 20px rgba(15,105,160,.20);transition:transform .2s ease,filter .2s ease,box-shadow .2s ease}
.stButton button:hover,.stDownloadButton button:hover{filter:brightness(1.13);box-shadow:0 10px 28px rgba(15,145,190,.28)}
.market-ticker{position:relative;mask-image:linear-gradient(90deg,transparent,#000 3%,#000 97%,transparent);border-color:rgba(86,215,232,.26);box-shadow:inset 0 1px 0 rgba(255,255,255,.04),0 8px 24px rgba(0,0,0,.13)}
.hero-chip{box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 0 16px rgba(86,215,232,.06);transition:all .2s ease}.hero-chip:hover{border-color:rgba(86,215,232,.65);background:rgba(86,215,232,.14)}
[data-testid="stExpander"]{transition:all .2s ease}[data-testid="stExpander"]:hover{border-color:rgba(86,215,232,.42);box-shadow:0 10px 28px rgba(0,0,0,.16)}
[data-testid="stDataFrame"]{border:1px solid rgba(74,139,190,.28);border-radius:13px;overflow:hidden}
@media(prefers-reduced-motion:reduce){.terminal-header{animation:none!important}*,*:before,*:after{transition:none!important}}


/* =====================================================
   ULTIMATE PRO PLUS SIDEBAR
   ===================================================== */
[data-testid="stSidebar"]{
  width: 310px !important;
  min-width: 310px !important;
  background:
    radial-gradient(ellipse at 15% 0%, rgba(37,99,235,.16), transparent 42%),
    radial-gradient(ellipse at 90% 45%, rgba(8,145,178,.10), transparent 38%),
    linear-gradient(180deg,#080f1d 0%,#070d18 58%,#050a13 100%) !important;
  border-right:1px solid rgba(91,155,205,.24) !important;
  box-shadow:18px 0 55px rgba(0,0,0,.28) !important;
}
[data-testid="stSidebar"] > div:first-child{padding:1.15rem .9rem 1.5rem !important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.62rem;}
.sidebar-brand{
  position:relative; overflow:hidden;
  padding:18px 16px 16px; border-radius:17px;
  background:linear-gradient(135deg,rgba(20,48,82,.96),rgba(8,27,43,.96) 62%,rgba(10,48,58,.94));
  border:1px solid rgba(86,215,232,.35);
  box-shadow:0 14px 35px rgba(0,0,0,.25),inset 0 1px 0 rgba(255,255,255,.06);
  margin-bottom:5px;
}
.sidebar-brand:after{
  content:"";position:absolute;width:170px;height:170px;right:-90px;top:-100px;
  border:1px solid rgba(86,215,232,.25);border-radius:50%;
  box-shadow:0 0 0 22px rgba(86,215,232,.035),0 0 0 46px rgba(86,215,232,.025);
}
.sidebar-brand .brand-mark{font:700 10px 'DM Mono',monospace;letter-spacing:2px;color:#67dce9}
.sidebar-brand .brand-name{font-size:23px;font-weight:800;letter-spacing:-1px;color:#f2f7ff;margin-top:7px}
.sidebar-brand .brand-sub{font:10px 'DM Mono',monospace;letter-spacing:1px;color:#8faac6;margin-top:5px}
.sidebar-section{
  color:#6f91b3;font:700 10px 'DM Mono',monospace;letter-spacing:1.7px;
  text-transform:uppercase;padding:8px 7px 2px;margin-top:4px;
}
.sidebar-status{
  display:flex;align-items:center;justify-content:space-between;gap:8px;
  padding:10px 12px;border:1px solid rgba(54,211,153,.22);
  border-radius:11px;background:rgba(16,62,55,.20);
  color:#a7c7d0;font:10px 'DM Mono',monospace;letter-spacing:.7px;
}
.sidebar-status b{color:#54e0ad;font-weight:700}
.sidebar-status .dot{display:inline-block;width:7px;height:7px;border-radius:50%;
  background:#36d399;box-shadow:0 0 12px rgba(54,211,153,.85);margin-right:7px}
/* Workspace options: premium compact navigation tiles */
[data-testid="stSidebar"] [role="radiogroup"]{
  display:flex;flex-direction:column;gap:7px !important;
  padding:5px 2px 8px;
}
[data-testid="stSidebar"] [role="radiogroup"] > label{
  position:relative;display:flex;align-items:center;min-height:46px;
  padding:9px 12px !important;
  border:1px solid rgba(103,145,183,.13) !important;
  border-radius:12px !important;
  background:linear-gradient(105deg,rgba(15,31,51,.82),rgba(10,23,39,.66));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.025),0 4px 12px rgba(0,0,0,.10);
  transition:all .22s cubic-bezier(.2,.75,.25,1) !important;
  overflow:hidden;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:before{
  content:"";position:absolute;left:0;top:9px;bottom:9px;width:3px;
  border-radius:0 5px 5px 0;background:transparent;transition:all .22s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover{
  background:linear-gradient(105deg,rgba(25,67,99,.75),rgba(13,38,58,.8)) !important;
  border-color:rgba(86,215,232,.35) !important;
  transform:translateX(4px);box-shadow:0 7px 20px rgba(0,0,0,.18),0 0 15px rgba(56,189,248,.06);
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked){
  background:linear-gradient(105deg,rgba(20,105,145,.36),rgba(20,58,82,.48),rgba(13,32,53,.86)) !important;
  border:1px solid rgba(86,215,232,.52) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 8px 24px rgba(0,0,0,.20),0 0 18px rgba(56,189,248,.10);
  transform:translateX(2px);
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked):before{
  background:linear-gradient(180deg,#67e8f9,#38bdf8);
  box-shadow:0 0 13px rgba(56,189,248,.8);
}
[data-testid="stSidebar"] [role="radiogroup"] > label p{
  color:#aebfd3 !important;font-size:12px !important;font-weight:650 !important;
  letter-spacing:.12px;transition:color .2s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover p{color:#e1f7ff !important}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p{
  color:#f0fcff !important;font-weight:800 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label input{
  accent-color:#56d7e8 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label [data-testid="stMarkdownContainer"]{
  display:flex;align-items:center;
}
.sidebar-active-workspace{
  margin:2px 2px 7px;padding:10px 12px;border-radius:11px;
  background:linear-gradient(110deg,rgba(15,74,99,.32),rgba(20,34,62,.58));
  border:1px solid rgba(86,215,232,.22);
  color:#8faec7;font:9px 'DM Mono',monospace;letter-spacing:1.1px;
}
.sidebar-active-workspace b{
  display:block;margin-top:5px;color:#dffaff;font:700 12px 'DM Sans',sans-serif;
  letter-spacing:.2px;
}
[data-testid="stSidebar"] [data-testid="stButton"] button{
  min-height:42px;border-radius:11px !important;
  background:linear-gradient(105deg,#126aa5,#087f91) !important;
  border:1px solid rgba(86,215,232,.42) !important;
  letter-spacing:.45px;font-size:11px;font-weight:800;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover{
  box-shadow:0 0 22px rgba(34,174,205,.22) !important;transform:translateY(-1px);
}
[data-testid="stSidebar"] [data-testid="stTextInput"] input{
  background:rgba(12,27,45,.9) !important;border:1px solid #263d59 !important;
  border-radius:10px !important;font-size:12px !important;
}
.sidebar-footnote{
  padding:11px 12px;border-radius:11px;background:rgba(12,24,40,.72);
  border:1px solid rgba(77,112,148,.22);color:#7890aa;
  font:10px 'DM Mono',monospace;line-height:1.8;
}
@media(max-width:900px){
  [data-testid="stSidebar"]{width:290px !important;min-width:290px !important;}
}


/* =====================================================
   NEXUS SIGNATURE SIDEBAR — INSTITUTIONAL EDITION
   ===================================================== */
[data-testid="stSidebar"]{
  width:326px !important; min-width:326px !important;
  background:
    radial-gradient(ellipse at 12% 2%,rgba(67,120,255,.20),transparent 34%),
    radial-gradient(ellipse at 100% 34%,rgba(28,207,201,.12),transparent 32%),
    radial-gradient(ellipse at 15% 100%,rgba(115,75,220,.10),transparent 38%),
    linear-gradient(180deg,#080f1d 0%,#080d19 52%,#050a13 100%) !important;
  border-right:1px solid rgba(116,166,218,.24) !important;
  box-shadow:22px 0 70px rgba(0,0,0,.34),inset -1px 0 0 rgba(255,255,255,.025) !important;
}
[data-testid="stSidebar"] > div:first-child{padding:1.05rem .85rem 1.2rem !important;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.58rem;}
.sidebar-brand{
  position:relative;isolation:isolate;overflow:hidden;
  padding:19px 17px 17px;border-radius:19px;margin:0 0 4px;
  background:linear-gradient(142deg,rgba(21,48,83,.98),rgba(9,27,48,.98) 54%,rgba(10,45,55,.96));
  border:1px solid rgba(112,194,235,.42);
  box-shadow:0 18px 42px rgba(0,0,0,.30),inset 0 1px 0 rgba(255,255,255,.10);
}
.sidebar-brand:before{content:"";position:absolute;z-index:-1;width:220px;height:220px;right:-118px;top:-142px;border-radius:50%;border:1px solid rgba(111,225,244,.27);box-shadow:0 0 0 24px rgba(111,225,244,.035),0 0 0 52px rgba(111,225,244,.025),0 0 65px rgba(54,189,226,.12);}
.sidebar-brand:after{content:"";position:absolute;left:0;right:0;bottom:0;height:2px;background:linear-gradient(90deg,transparent,#5ce1ee 24%,#668fff 68%,transparent);opacity:.8;}
.sidebar-brand .brand-mark{font:700 9px 'DM Mono',monospace;letter-spacing:2.2px;color:#7ce7f1;}
.sidebar-brand .brand-name{font-size:25px;font-weight:800;letter-spacing:-1.25px;line-height:1.08;color:#f5f8ff;margin-top:10px;text-shadow:0 3px 22px rgba(80,190,230,.15);}
.sidebar-brand .brand-sub{font:9px 'DM Mono',monospace;letter-spacing:1.15px;color:#9bb5d1;margin-top:8px;}
.sidebar-section{display:flex;align-items:center;gap:9px;color:#7898ba;font:700 9px 'DM Mono',monospace;letter-spacing:1.65px;text-transform:uppercase;padding:11px 7px 3px;margin-top:2px;}
.sidebar-section:after{content:"";height:1px;flex:1;background:linear-gradient(90deg,rgba(91,139,184,.30),transparent);}
.sidebar-status{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:11px 12px;border:1px solid rgba(75,207,171,.25);border-radius:12px;background:linear-gradient(110deg,rgba(17,69,62,.34),rgba(10,31,42,.60));box-shadow:inset 0 1px 0 rgba(255,255,255,.035),0 8px 20px rgba(0,0,0,.12);color:#abc7d3;font:9px 'DM Mono',monospace;letter-spacing:1px;}
.sidebar-status b{color:#69e6b7;font-weight:700;letter-spacing:1.1px;}
.sidebar-status .dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#45dfaa;box-shadow:0 0 0 4px rgba(69,223,170,.10),0 0 13px rgba(69,223,170,.85);margin-right:8px;}
[data-testid="stSidebar"] [role="radiogroup"]{display:flex;flex-direction:column;gap:6px!important;padding:5px 1px 7px;}
[data-testid="stSidebar"] [role="radiogroup"]>label{position:relative;display:flex;align-items:center;min-height:44px;padding:8px 12px!important;border:1px solid rgba(108,147,187,.12)!important;border-radius:12px!important;background:linear-gradient(110deg,rgba(17,32,53,.82),rgba(10,21,37,.72));box-shadow:inset 0 1px 0 rgba(255,255,255,.025);transition:all .2s ease!important;}
[data-testid="stSidebar"] [role="radiogroup"]>label:before{content:"";position:absolute;left:0;top:10px;bottom:10px;width:2px;border-radius:0 4px 4px 0;background:transparent;transition:all .2s ease;}
[data-testid="stSidebar"] [role="radiogroup"]>label:hover{transform:translateX(3px);background:linear-gradient(110deg,rgba(29,66,101,.76),rgba(14,37,57,.88))!important;border-color:rgba(100,208,231,.32)!important;box-shadow:0 7px 20px rgba(0,0,0,.18);}
[data-testid="stSidebar"] [role="radiogroup"]>label:has(input:checked){background:linear-gradient(105deg,rgba(20,103,145,.42),rgba(20,54,83,.62),rgba(12,28,49,.92))!important;border:1px solid rgba(93,211,233,.48)!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 8px 24px rgba(0,0,0,.22),0 0 18px rgba(56,189,248,.08);}
[data-testid="stSidebar"] [role="radiogroup"]>label:has(input:checked):before{background:linear-gradient(180deg,#8af3fa,#4c9dff);box-shadow:0 0 14px rgba(80,205,239,.85);}
[data-testid="stSidebar"] [role="radiogroup"]>label p{color:#a9bad0!important;font-size:11.5px!important;font-weight:650!important;letter-spacing:.15px;}
[data-testid="stSidebar"] [role="radiogroup"]>label:hover p{color:#e8faff!important;}
[data-testid="stSidebar"] [role="radiogroup"]>label:has(input:checked) p{color:#f1fcff!important;font-weight:800!important;}
[data-testid="stSidebar"] [role="radiogroup"]>label input{accent-color:#64ddec!important;}
.sidebar-active-workspace{padding:12px 13px;border-radius:12px;background:linear-gradient(115deg,rgba(14,72,98,.38),rgba(21,34,65,.62));border:1px solid rgba(94,196,224,.25);box-shadow:inset 0 1px 0 rgba(255,255,255,.04);color:#88a9c6;font:9px 'DM Mono',monospace;letter-spacing:1.25px;}
.sidebar-active-workspace b{display:block;margin-top:6px;color:#e8faff;font:800 13px 'Manrope',sans-serif;letter-spacing:.1px;}
[data-testid="stSidebar"] [data-testid="stButton"] button{min-height:45px;border-radius:12px!important;background:linear-gradient(105deg,#155c9d,#087f91 58%,#126c83)!important;border:1px solid rgba(102,218,237,.46)!important;color:#f5fdff!important;font-size:10px;font-weight:800;letter-spacing:.75px;box-shadow:0 9px 25px rgba(0,105,158,.20),inset 0 1px 0 rgba(255,255,255,.12);}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover{filter:brightness(1.14);transform:translateY(-2px);box-shadow:0 13px 30px rgba(0,145,185,.25)!important;}
.sidebar-footnote{padding:12px 13px;border-radius:12px;background:linear-gradient(135deg,rgba(15,29,49,.92),rgba(9,19,34,.88));border:1px solid rgba(89,126,166,.22);box-shadow:inset 0 1px 0 rgba(255,255,255,.025);color:#829ab5;font:9px 'DM Mono',monospace;line-height:2;letter-spacing:.45px;}
.sidebar-mini-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:2px 0 3px;}
.sidebar-mini-card{padding:10px 11px;border-radius:11px;background:rgba(14,29,48,.78);border:1px solid rgba(93,133,175,.20);}
.sidebar-mini-card span{display:block;color:#7692b1;font:8px 'DM Mono',monospace;letter-spacing:1px;}
.sidebar-mini-card strong{display:block;color:#e3f5ff;font:700 13px 'Manrope',sans-serif;margin-top:5px;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{color:#7790ab!important;font-size:9px!important;letter-spacing:.65px;}
@media(max-width:900px){[data-testid="stSidebar"]{width:300px!important;min-width:300px!important;}}
@media(prefers-reduced-motion:reduce){[data-testid="stSidebar"] *,[data-testid="stSidebar"] *:before{transition:none!important;animation:none!important;}}


/* =====================================================
   SIDEBAR SPACING REPAIR — CLEAN VERTICAL RHYTHM
   Prevent section labels, buttons and session details
   from visually colliding in compact sidebar layouts.
   ===================================================== */
[data-testid="stSidebar"] > div:first-child {
  padding: 1.15rem 0.95rem 1.65rem !important;
  box-sizing: border-box !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  gap: .82rem !important;
}
[data-testid="stSidebar"] .sidebar-brand {
  margin: 0 0 .28rem !important;
}
[data-testid="stSidebar"] .sidebar-status {
  margin: .08rem 0 .12rem !important;
  min-height: 42px;
  box-sizing: border-box;
}
[data-testid="stSidebar"] .sidebar-mini-grid {
  margin: .12rem 0 .22rem !important;
}
[data-testid="stSidebar"] .sidebar-section {
  display: flex !important;
  align-items: center !important;
  min-height: 19px !important;
  height: auto !important;
  padding: 5px 7px 4px !important;
  margin: .48rem 0 .20rem !important;
  line-height: 1.45 !important;
  white-space: normal !important;
  overflow: visible !important;
  box-sizing: border-box !important;
}
[data-testid="stSidebar"] .sidebar-active-workspace {
  margin: .20rem 2px .38rem !important;
  padding: 12px 13px !important;
  line-height: 1.55 !important;
  overflow-wrap: anywhere;
  box-sizing: border-box !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] {
  margin: .10rem 0 .25rem !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  gap: 7px !important;
  padding: 5px 1px 8px !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] {
  margin: .22rem 0 .42rem !important;
}
[data-testid="stSidebar"] [data-testid="stButton"] button {
  min-height: 46px !important;
  height: auto !important;
  padding: 11px 12px !important;
  line-height: 1.35 !important;
  white-space: normal !important;
  overflow-wrap: anywhere !important;
  box-sizing: border-box !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  margin: .10rem 0 .28rem !important;
  padding: 0 2px !important;
  line-height: 1.45 !important;
}
[data-testid="stSidebar"] .sidebar-footnote {
  margin: .12rem 0 .42rem !important;
  padding: 13px 13px !important;
  line-height: 1.9 !important;
  overflow-wrap: anywhere;
  box-sizing: border-box !important;
}
[data-testid="stSidebar"] {
  overflow-x: hidden !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] {
  min-width: 0 !important;
}
@media (max-width: 900px) {
  [data-testid="stSidebar"] > div:first-child {
    padding-left: .82rem !important;
    padding-right: .82rem !important;
  }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CONSTANTS
# =========================================================

MARKET_SYMBOLS = {
    "EUR/USD": "FX:EURUSD",
    "GBP/JPY": "FX:GBPJPY",
    "XAU/USD": "OANDA:XAUUSD"
}

TIMEFRAMES = {
    "1 Minute": "1",
    "5 Minutes": "5",
    "15 Minutes": "15",
    "30 Minutes": "30",
    "1 Hour": "60",
    "4 Hours": "240",
    "1 Day": "1D"
}


# =========================================================
# HELPERS
# =========================================================

def prepare_data(df):
    """Normalize market OHLC data for chart and analysis."""
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()
    required = ["Open", "High", "Low", "Close"]

    if not all(col in data.columns for col in required):
        return pd.DataFrame()

    data = data.dropna(subset=required).reset_index()

    if "Date" not in data.columns:
        first_col = data.columns[0]
        data.rename(columns={first_col: "Date"}, inplace=True)

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"])

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data.dropna(subset=required).reset_index(drop=True)


# =========================================================
# BASIC SMC DETECTION FOR OVERVIEW
# =========================================================

def detect_smc(data, left=3, right=3, lookback=20):
    df = prepare_data(data)

    result = {
        "bos": [],
        "order_blocks": [],
        "zones": []
    }

    if len(df) < left + right + 5:
        return result

    last_high = None
    last_low = None
    high_broken = False
    low_broken = False

    for i in range(left + right, len(df)):
        pivot_index = i - right
        start = pivot_index - left
        end = pivot_index + right + 1
        window = df.iloc[start:end]

        pivot_high = df.loc[pivot_index, "High"]
        pivot_low = df.loc[pivot_index, "Low"]

        if (
            pivot_high == window["High"].max()
            and (window["High"] == pivot_high).sum() == 1
        ):
            last_high = pivot_high
            high_broken = False
            result["zones"].append({
                "type": "SUPPLY",
                "time": df.loc[pivot_index, "Date"],
                "top": float(df.loc[pivot_index, "High"]),
                "bottom": float(df.loc[pivot_index, "Low"])
            })

        if (
            pivot_low == window["Low"].min()
            and (window["Low"] == pivot_low).sum() == 1
        ):
            last_low = pivot_low
            low_broken = False
            result["zones"].append({
                "type": "DEMAND",
                "time": df.loc[pivot_index, "Date"],
                "top": float(df.loc[pivot_index, "High"]),
                "bottom": float(df.loc[pivot_index, "Low"])
            })

        close = df.loc[i, "Close"]
        event_type = None
        broken_level = None

        if last_high is not None and not high_broken and close > last_high:
            event_type = "BULLISH BOS"
            broken_level = last_high
            high_broken = True
        elif last_low is not None and not low_broken and close < last_low:
            event_type = "BEARISH BOS"
            broken_level = last_low
            low_broken = True

        if event_type:
            result["bos"].append({
                "type": event_type,
                "time": df.loc[i, "Date"],
                "level": float(broken_level)
            })

            start_search = max(0, i - lookback)

            for j in range(i - 1, start_search - 1, -1):
                candle = df.iloc[j]
                bullish = candle["Close"] > candle["Open"]
                bearish = candle["Close"] < candle["Open"]

                if event_type == "BULLISH BOS" and bearish:
                    result["order_blocks"].append({
                        "type": "BULLISH OB",
                        "time": candle["Date"],
                        "top": float(candle["High"]),
                        "bottom": float(candle["Low"])
                    })
                    break

                if event_type == "BEARISH BOS" and bullish:
                    result["order_blocks"].append({
                        "type": "BEARISH OB",
                        "time": candle["Date"],
                        "top": float(candle["High"]),
                        "bottom": float(candle["Low"])
                    })
                    break

    return result


# =========================================================
# OVERVIEW CHART
# =========================================================

def create_smc_chart(data, market, analysis):
    df = prepare_data(data)
    if df.empty:
        return None

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price",
        increasing_line_color="#22C55E",
        decreasing_line_color="#EF4444"
    ))

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["EMA20"], name="EMA 20",
        line=dict(color="#FBBF24", width=1.5)
    ))

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["EMA50"], name="EMA 50",
        line=dict(color="#A78BFA", width=1.5)
    ))

    last_date = df["Date"].iloc[-1]

    for block in analysis.get("order_blocks", []):
        color = (
            "rgba(34,197,94,0.15)"
            if block.get("type") == "BULLISH OB"
            else "rgba(239,68,68,0.15)"
        )
        fig.add_shape(
            type="rect",
            x0=block["time"], x1=last_date,
            y0=block["bottom"], y1=block["top"],
            fillcolor=color, line=dict(width=1), layer="below"
        )

    for zone in analysis.get("zones", []):
        color = (
            "rgba(239,68,68,0.12)"
            if zone.get("type") == "SUPPLY"
            else "rgba(59,130,246,0.12)"
        )
        fig.add_shape(
            type="rect",
            x0=zone["time"], x1=last_date,
            y0=zone["bottom"], y1=zone["top"],
            fillcolor=color, line=dict(width=1), layer="below"
        )

    for event in analysis.get("bos", []):
        bullish = event.get("type") == "BULLISH BOS"
        color = "#22C55E" if bullish else "#EF4444"
        fig.add_annotation(
            x=event["time"],
            y=event["level"],
            text=event["type"],
            showarrow=True,
            arrowhead=2,
            arrowcolor=color,
            font=dict(color=color, size=10)
        )

    fig.update_layout(
        title=dict(text=f"{market} | AI SMART MONEY CHART", font=dict(size=17)),
        template="plotly_dark",
        paper_bgcolor="#101A2D",
        plot_bgcolor="#101A2D",
        font=dict(color="#DCE6F1"),
        height=680,
        margin=dict(l=15, r=15, t=65, b=25),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0),
        xaxis=dict(showgrid=False, rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#263752", side="right")
    )
    return fig


# =========================================================
# TRADINGVIEW EMBED - FULL SCREEN
# =========================================================

def tradingview_chart(symbol, interval):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            html, body {{
                margin: 0;
                padding: 0;
                width: 100%;
                height: 100%;
                overflow: hidden;
                background: #080D18;
            }}
            #tv_chart {{
                width: 100%;
                height: 100%;
            }}
            #fullscreenBtn {{
                position: absolute;
                top: 12px;
                right: 20px;
                z-index: 9999;
                padding: 9px 15px;
                background: #1677D2;
                color: white;
                border: 1px solid #2589E7;
                border-radius: 7px;
                font-size: 13px;
                font-weight: bold;
                cursor: pointer;
            }}
            #fullscreenBtn:hover {{
                background: #2589E7;
            }}
        </style>
    </head>
    <body>
        <button id="fullscreenBtn" onclick="toggleFullscreen()">
            ⛶ Full Screen
        </button>

        <div id="tv_chart"></div>

        <script src="https://s3.tradingview.com/tv.js"></script>
        <script>
            new TradingView.widget({{
                "autosize": true,
                "symbol": "{symbol}",
                "interval": "{interval}",
                "timezone": "Asia/Kolkata",
                "theme": "dark",
                "style": "1",
                "locale": "en",
                "enable_publishing": false,
                "allow_symbol_change": true,
                "container_id": "tv_chart",
                "hide_side_toolbar": false,
                "withdateranges": true,
                "details": true,
                "calendar": false,
                "hotlist": false,
                "save_image": true,
                "support_host": "https://www.tradingview.com"
            }});

            function toggleFullscreen() {{
                const page = document.documentElement;

                if (!document.fullscreenElement) {{
                    if (page.requestFullscreen) {{
                        page.requestFullscreen().then(() => {{
                            window.dispatchEvent(new Event("resize"));
                        }}).catch(error => {{
                            console.log("Fullscreen unavailable:", error);
                        }});
                    }}
                }} else {{
                    document.exitFullscreen();
                }}
            }}

            document.addEventListener("fullscreenchange", function() {{
                const button = document.getElementById("fullscreenBtn");

                button.innerText = document.fullscreenElement
                    ? "✕ Exit Full Screen"
                    : "⛶ Full Screen";

                setTimeout(() => {{
                    window.dispatchEvent(new Event("resize"));
                }}, 300);
            }});
        </script>
    </body>
    </html>
    """

    components.html(
        html_code,
        height=750,
        scrolling=False
    )


# =========================================================
# SESSION STATE
# =========================================================

if "market_data" not in st.session_state:
    st.session_state.market_data = None

if "news" not in st.session_state:
    st.session_state.news = {}

if "updated" not in st.session_state:
    st.session_state.updated = None

if "refresh_error" not in st.session_state:
    st.session_state.refresh_error = None

if "market_data_last_fetch_epoch" not in st.session_state:
    st.session_state.market_data_last_fetch_epoch = 0.0

# Yahoo Finance is polled conservatively. The source still controls actual quote latency.
AUTO_REFRESH_SECONDS = 60
if st_autorefresh is not None:
    st_autorefresh(interval=AUTO_REFRESH_SECONDS * 1000, key="nexus_market_data_auto_refresh")

now_epoch = time.time()
should_auto_fetch = (
    st.session_state.market_data is None
    or now_epoch - st.session_state.market_data_last_fetch_epoch >= AUTO_REFRESH_SECONDS
)
if should_auto_fetch:
    try:
        fresh_market_data = get_market_data()
        if fresh_market_data:
            st.session_state.market_data = fresh_market_data
            st.session_state.updated = datetime.now().strftime("%d %b %Y | %H:%M:%S")
            st.session_state.market_data_last_fetch_epoch = now_epoch
            st.session_state.refresh_error = None
        elif st.session_state.market_data is None:
            st.session_state.refresh_error = "Yahoo Finance returned no market candles. Please retry shortly."
            st.session_state.market_data_last_fetch_epoch = now_epoch
    except Exception as error:
        st.session_state.refresh_error = f"Automatic market-data refresh failed: {error}"
        st.session_state.market_data_last_fetch_epoch = now_epoch

if "virtual_balance" not in st.session_state:
    st.session_state.virtual_balance = 10000.0

if "virtual_trades" not in st.session_state:
    st.session_state.virtual_trades = []

if "assistant_session_id" not in st.session_state:
    try:
        # URL token survives a browser refresh, allowing the same chat archive to reload.
        saved_session_token = st.query_params.get("assistant_id")
        if not saved_session_token:
            saved_session_token = uuid.uuid4().hex
            st.query_params["assistant_id"] = saved_session_token
        st.session_state.assistant_session_id = str(saved_session_token)
    except Exception:
        st.session_state.assistant_session_id = uuid.uuid4().hex
if "assistant_chat_id" not in st.session_state:
    st.session_state.assistant_chat_id = uuid.uuid4().hex
if "assistant_history" not in st.session_state:
    st.session_state.assistant_history = []


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

WORKSPACES = [
    "Command Center",
    "Market Lab",
    "Strategy Backtest",
    "Overview",
    "AI Chart Analysis",
    "TradingView Terminal",
    "Technical Analysis",
    "Risk Monitor",
    "News Intelligence",
    "Paper Trading"
]

WORKSPACE_ICONS = {
    "Command Center": "⌘",
    "Market Lab": "◈",
    "Strategy Backtest": "▥",
    "Overview": "◫",
    "AI Chart Analysis": "✧",
    "TradingView Terminal": "▤",
    "Technical Analysis": "⌁",
    "Risk Monitor": "◉",
    "News Intelligence": "◎",
    "Paper Trading": "▣"
}

WORKSPACE_DESCRIPTIONS = {
    "Command Center": "Your central trading intelligence dashboard",
    "Market Lab": "Live market data and instrument research",
    "Strategy Backtest": "Test strategy ideas against historical data",
    "Overview": "A quick snapshot of market conditions",
    "AI Chart Analysis": "AI-assisted chart and pattern insights",
    "TradingView Terminal": "Interactive charting workspace",
    "Technical Analysis": "Indicators, trends and technical signals",
    "Risk Monitor": "Exposure, position and risk overview",
    "News Intelligence": "Market headlines and event intelligence",
    "Paper Trading": "Practice trades in a simulated environment"
}

with st.sidebar:
    data_ready = st.session_state.market_data is not None
    status_label = "SNAPSHOT READY" if data_ready else "AWAITING DATA"
    status_color = "#69e6b7" if data_ready else "#f3c66b"
    status_bg = "rgba(17,69,62,.34)" if data_ready else "rgba(91,64,22,.22)"

    st.markdown("""
    <div class="sidebar-brand">
      <div class="brand-mark">◈ &nbsp; NEXUS INTELLIGENCE</div>
      <div class="brand-name">TRADING AI</div>
      <div class="brand-sub">ULTIMATE PRO PLUS &nbsp; / &nbsp; INSTITUTIONAL TERMINAL</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="sidebar-status" style="border-color:{status_color}44;background:{status_bg}">'
        f'<span><i class="dot" style="background:{status_color};box-shadow:0 0 12px {status_color}99"></i>DATA ENGINE</span>'
        f'<b style="color:{status_color}">{status_label}</b></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-mini-grid">'
        '<div class="sidebar-mini-card"><span>WORKSPACES</span><strong>10 MODULES</strong></div>'
        '<div class="sidebar-mini-card"><span>OPERATING MODE</span><strong>PAPER / RESEARCH</strong></div>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-section">01 / Workspace navigation</div>', unsafe_allow_html=True)
    page = st.radio(
        "WORKSPACE",
        WORKSPACES,
        format_func=lambda item: f"{WORKSPACE_ICONS.get(item, '•')}   {item}",
        label_visibility="collapsed",
        key="workspace_navigation"
    )
    st.markdown(
        '<div class="sidebar-active-workspace">ACTIVE WORKSPACE'
        f'<b>{html.escape(page)}</b>'
        f'{html.escape(WORKSPACE_DESCRIPTIONS.get(page, ""))}</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-section">02 / Data operations</div>', unsafe_allow_html=True)
    if st.button("↻  SYNCHRONIZE MARKET DATA", use_container_width=True):
        with st.spinner("Synchronizing market intelligence feeds..."):
            try:
                market_data_result = get_market_data()
                news_results = news_agent()

                st.session_state.market_data = market_data_result
                st.session_state.news = news_results or {}
                st.session_state.updated = datetime.now().strftime(
                    "%d %b %Y | %H:%M:%S"
                )
                st.session_state.market_data_last_fetch_epoch = time.time()
                st.session_state.refresh_error = None

            except Exception as error:
                st.session_state.refresh_error = str(error)

    st.markdown('<div class="sidebar-section">03 / Session intelligence</div>', unsafe_allow_html=True)
    if st.session_state.updated:
        st.caption("LAST SUCCESSFUL DATA SYNC")
        st.markdown(
            f'<div class="sidebar-footnote">◷ &nbsp; {html.escape(st.session_state.updated)}<br>'
            'SOURCE &nbsp; / &nbsp; FETCHED DATA SNAPSHOT</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="sidebar-footnote">◷ &nbsp; No successful sync in this session<br>'
            'SOURCE &nbsp; / &nbsp; NOT YET FETCHED</div>',
            unsafe_allow_html=True
        )

    if st.session_state.refresh_error:
        st.warning("Latest data sync reported an error. Check the main panel for details.")

    st.markdown('<div class="sidebar-section">04 / Platform architecture</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-footnote">'
        '◈ &nbsp; MULTI-AGENT RESEARCH ENGINE<br>'
        '⌁ &nbsp; PYTHON ANALYTICS CORE<br>'
        '◇ &nbsp; TECHNICAL / RISK / NEWS LAYERS<br>'
        '◎ &nbsp; EDUCATIONAL / PAPER-ONLY MODE'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div style="text-align:center;color:#526d8a;font:8px DM Mono,monospace;letter-spacing:1.35px;padding:9px 2px 0">'
        'NEXUS INTELLIGENCE  •  RESEARCH TERMINAL</div>',
        unsafe_allow_html=True
    )

# HEADER
# =========================================================

st.markdown(f"""
<div class="terminal-header">
    <div class="section-label"><span class="pulse-dot"></span>AI MARKET RESEARCH PLATFORM &nbsp; / &nbsp; {datetime.now().strftime('%A, %d %B %Y')}</div>
    <h1>TRADING INTELLIGENCE AI</h1>
    <div class="terminal-subtitle">Bloomberg-inspired market workspace &nbsp; • &nbsp; Multi-Agent Research &nbsp; • &nbsp; Smart Money Intelligence</div><div style="margin-top:12px"><span class="hero-chip">◈ MULTI-AGENT ENGINE</span><span class="hero-chip">⌁ QUANT WORKBENCH</span><span class="hero-chip">◎ PAPER MODE</span></div>
</div>
""", unsafe_allow_html=True)

if st.session_state.refresh_error:
    st.error(st.session_state.refresh_error)

if st_autorefresh is None:
    st.caption("Auto-refresh package missing — install `streamlit-autorefresh` to enable 60-second automatic refresh.")
else:
    st.caption("Market data auto-refresh: every 60 seconds · Yahoo Finance 15-minute candles · availability/latency may vary.")

if st.session_state.market_data is None:
    st.info(
        "Market data abhi load nahi hua. Sidebar se SYNCHRONIZE MARKET DATA karo. "
        "Floating AI Assistant bottom-right se bina market snapshot ke bhi open ho sakta hai."
    )


# =========================================================
# PROCESS DATA AND AGENTS
# =========================================================

market_data = st.session_state.market_data or {}
news_results = st.session_state.news or {}
results = {}

for market, raw_data in market_data.items():
    try:
        data = prepare_data(raw_data)
        if data.empty:
            continue

        technical = technical_agent(raw_data)
        risk = risk_agent(raw_data)
        smc = detect_smc(raw_data)
        market_news = news_results.get(market, [])

        results[market] = {
            "data": raw_data,
            "technical": technical,
            "risk": risk,
            "smc": smc,
            "news": market_news
        }

    except Exception as error:
        st.warning(f"{market} analysis issue: {error}")

available = list(results.keys())

# =========================================================
# GLOBAL FLOATING GEMINI ASSISTANT — PREMIUM DOCK
# =========================================================

st.markdown("""
<style>
/* Keyed dock is fixed to the viewport, not the scrolling page flow. */
.st-key-floating_assistant_dock {
    position: fixed !important;
    right: 24px !important;
    bottom: 24px !important;
    width: max-content !important;
    max-width: calc(100vw - 32px) !important;
    z-index: 2147483000 !important;
    margin: 0 !important;
    padding: 0 !important;
    pointer-events: auto !important;
}
.st-key-floating_assistant_dock [data-testid="stVerticalBlock"] {
    gap: 0 !important;
}
.st-key-floating_assistant_dock div[data-testid="stPopover"] {
    position: relative !important;
    width: auto !important;
    margin: 0 !important;
}
.st-key-floating_assistant_dock div[data-testid="stPopover"] > button {
    min-height: 54px !important;
    padding: 0 22px !important;
    border-radius: 999px !important;
    border: 1px solid rgba(111,231,246,.72) !important;
    color: #f5fcff !important;
    background: linear-gradient(115deg,#123c68 0%,#087e91 55%,#12a18d 100%) !important;
    font-size: 12px !important;
    white-space: nowrap !important;
    font-weight: 850 !important;
    letter-spacing: .35px !important;
    box-shadow: 0 14px 38px rgba(0,0,0,.42), 0 0 0 5px rgba(36,190,220,.075), 0 0 28px rgba(40,190,220,.22) !important;
    transition: transform .2s ease, filter .2s ease, box-shadow .2s ease !important;
}
.st-key-floating_assistant_dock div[data-testid="stPopover"] > button:hover {
    transform: translateY(-3px) scale(1.025) !important;
    filter: brightness(1.13) !important;
    box-shadow: 0 18px 44px rgba(0,0,0,.48), 0 0 34px rgba(40,190,220,.34) !important;
}
/* Premium chat panel. Streamlit's popover content is kept scrollable. */
div[data-testid="stPopoverBody"] {
    width: min(410px, calc(100vw - 32px)) !important;
    max-width: min(410px, calc(100vw - 32px)) !important;
    max-height: min(690px, calc(100vh - 110px)) !important;
    overflow-y: auto !important;
    padding: 18px !important;
    border: 1px solid rgba(92,205,229,.30) !important;
    border-radius: 22px !important;
    background: linear-gradient(155deg,rgba(13,27,47,.99),rgba(7,16,30,.99)) !important;
    box-shadow: 0 24px 80px rgba(0,0,0,.58), inset 0 1px 0 rgba(255,255,255,.06) !important;
    backdrop-filter: blur(22px) !important;
}
div[data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] p {
    color: #c4d5e8;
}
div[data-testid="stPopoverBody"] [data-testid="stChatMessage"] {
    border: 1px solid rgba(111,151,190,.16);
    border-radius: 14px;
    background: rgba(18,35,57,.68);
    padding: 10px 12px;
}
div[data-testid="stPopoverBody"] [data-testid="stTextInput"] input {
    min-height: 44px !important;
    border-radius: 12px !important;
    background: rgba(6,15,28,.92) !important;
    border: 1px solid rgba(94,177,207,.32) !important;
    color: #f1f8ff !important;
}
div[data-testid="stPopoverBody"] [data-testid="stFormSubmitButton"] button {
    min-height: 43px !important;
    border-radius: 12px !important;
    color: #f4fdff !important;
    font-weight: 800 !important;
    background: linear-gradient(110deg,#12659a,#078c91) !important;
    border: 1px solid rgba(106,225,236,.45) !important;
}
@media(max-width:640px) {
    .st-key-floating_assistant_dock { right: 12px !important; bottom: 12px !important; max-width: calc(100vw - 24px) !important; }
    .st-key-floating_assistant_dock div[data-testid="stPopover"] > button { min-height: 48px !important; padding: 0 16px !important; }
    div[data-testid="stPopoverBody"] { width: min(390px,calc(100vw - 24px)) !important; max-width: calc(100vw - 24px) !important; }
}
@media(prefers-reduced-motion:reduce) {
    .st-key-floating_assistant_dock div[data-testid="stPopover"] > button { transition: none !important; }
}
</style>
""", unsafe_allow_html=True)

with st.container(key="floating_assistant_dock"):
    with st.popover("✦  OPEN AI ASSISTANT", help="Open your floating Trading Intelligence AI assistant"):
        st.markdown("""
        <div style="padding:2px 0 13px;border-bottom:1px solid rgba(106,177,207,.20);margin-bottom:13px">
          <div style="font:800 9px ui-monospace,monospace;letter-spacing:2px;color:#69dce9">NEXUS INTELLIGENCE / LIVE CHAT</div>
          <div style="font-size:21px;font-weight:850;letter-spacing:-.6px;color:#f3f8ff;margin-top:5px">Trading Intelligence AI</div>
          <div style="font-size:11px;color:#91abc5;margin-top:4px">Gemini 3.5 Flash-Lite · Market-aware research · Hinglish</div>
        </div>
        """, unsafe_allow_html=True)

        status_col1, status_col2 = st.columns(2)
        status_col1.caption("◉ Dashboard context")
        status_col2.caption("◇ Educational research")

        st.selectbox(
            "Assistant voice",
            ["Auto", "Female", "Male"],
            index=0,
            key="assistant_voice_style",
            help="Microsoft Neural TTS: natural Hindi/Hinglish female Swara ya male Madhur voice."
        )

        history_col, new_col = st.columns([3, 1])
        saved_chats = list_assistant_chats()
        chat_options = {f"{row[1]} · {row[2][5:16]}": row[0] for row in saved_chats}
        if chat_options:
            selected_chat_label = history_col.selectbox(
                "Saved conversations", list(chat_options.keys()),
                index=next((i for i, value in enumerate(chat_options.values()) if value == st.session_state.assistant_chat_id), 0),
                label_visibility="collapsed", key="assistant_saved_chat_selector"
            )
            selected_chat_id = chat_options[selected_chat_label]
            if selected_chat_id != st.session_state.assistant_chat_id:
                load_assistant_chat(selected_chat_id)
                st.rerun()
        else:
            history_col.caption("No saved chats yet")

        if new_col.button("＋ New", key="floating_assistant_new_chat", use_container_width=True):
            save_assistant_chat()
            st.session_state.assistant_chat_id = uuid.uuid4().hex
            st.session_state.assistant_history = []
            if "assistant_saved_chat_selector" in st.session_state:
                del st.session_state["assistant_saved_chat_selector"]
            st.rerun()

        if not st.session_state.get("assistant_history"):
            st.markdown("**Welcome! Main kis cheez mein help karun?**")
            st.caption("Try: EUR/USD news impact · XAU/USD analysis · SMC liquidity sweep · Risk calculation")
        else:
            render_assistant_messages(limit=8)

        with st.form("floating_assistant_form", clear_on_submit=True):
            floating_prompt = st.text_input(
                "Message",
                placeholder="Market, news, SMC ya risk ke baare mein poochho...",
                label_visibility="collapsed"
            )
            floating_send = st.form_submit_button("➤  Send message", use_container_width=True)

        if floating_send and floating_prompt.strip():
            with st.spinner("AI dashboard context analyze kar raha hai..."):
                floating_answer = ask_gemini(floating_prompt.strip(), "floating")
            if st.session_state.get("assistant_history") and st.session_state.assistant_history[-1].get("content") == floating_answer:
                st.session_state.assistant_history[-1]["speech_summary"] = make_fallback_speech_brief(floating_answer, 65)
            else:
                st.session_state.assistant_history.append({"role": "user", "content": floating_prompt.strip()})
                st.session_state.assistant_history.append({
                    "role": "assistant", "content": floating_answer,
                    "speech_summary": make_fallback_speech_brief(floating_answer, 65)
                })
                st.session_state.assistant_history = st.session_state.assistant_history[-24:]
            save_assistant_chat()
            st.rerun()
if not results:
    st.error("No usable market data available yet. Sidebar se market data synchronize karo.")
    st.stop()


# =========================================================
# WORKSPACE HEADER
# =========================================================

top_col1, top_col2 = st.columns([3, 1])

with top_col1:
    st.markdown(
        '<p class="section-label">CURRENT WORKSPACE</p>',
        unsafe_allow_html=True
    )
    st.markdown(f"### {page}")

with top_col2:
    st.markdown(
        '<p style="text-align:right;color:#4ADE80;">'
        '● RESEARCH ACTIVE</p>',
        unsafe_allow_html=True
    )

st.divider()

# Compact market strip: clearly reflects the last fetched candle, not a live exchange stream.
ticker_parts = []
for ticker_market in available:
    ticker_frame = prepare_data(results[ticker_market]["data"])
    if len(ticker_frame) >= 2:
        ticker_last = float(ticker_frame["Close"].iloc[-1])
        ticker_prev = float(ticker_frame["Close"].iloc[-2])
        ticker_pct = ((ticker_last / ticker_prev) - 1) * 100 if ticker_prev else 0
        ticker_class = "ticker-up" if ticker_pct > 0 else "ticker-down" if ticker_pct < 0 else "ticker-neutral"
        ticker_parts.append(
            f'<span class="ticker-item">{html.escape(ticker_market)} '
            f'<b>{ticker_last:,.5f}</b> '
            f'<span class="{ticker_class}">{ticker_pct:+.3f}%</span></span>'
        )
if ticker_parts:
    st.markdown(
        '<div class="market-ticker"><span class="ticker-neutral">● SNAPSHOT</span>'
        + "".join(ticker_parts)
        + '<span style="color:#6f89a8">FETCHED DATA • NOT TICK-BY-TICK</span></div>',
        unsafe_allow_html=True
    )


# =========================================================
# MARKET LAB - QUANTITATIVE EXPLORER
# =========================================================

if page == "Market Lab":
    st.markdown('<p class="section-label">QUANTITATIVE RESEARCH / INDICATOR WORKBENCH</p>', unsafe_allow_html=True)
    st.subheader("Market Lab")
    st.caption("Explore price structure, momentum, volatility and cross-market relationships using your fetched OHLC dataset.")
    lab_market = st.selectbox("Instrument", available, key="market_lab_instrument")
    lab_df = prepare_data(results[lab_market]["data"]).copy()

    if len(lab_df) < 5:
        st.warning("Not enough candles for the indicator workbench.")
    else:
        close = lab_df["Close"].astype(float)
        high = lab_df["High"].astype(float)
        low = lab_df["Low"].astype(float)
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / loss.replace(0, pd.NA)
        lab_df["RSI14"] = (100 - (100 / (1 + rs))).fillna(50)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        lab_df["MACD"] = ema12 - ema26
        lab_df["MACD_SIGNAL"] = lab_df["MACD"].ewm(span=9, adjust=False).mean()
        lab_df["EMA20"] = close.ewm(span=20, adjust=False).mean()
        lab_df["EMA50"] = close.ewm(span=50, adjust=False).mean()
        lab_df["ATR14"] = (high - low).rolling(14, min_periods=1).mean()

        latest_lab = lab_df.iloc[-1]
        prior_lab = lab_df.iloc[-2]
        move_lab = ((latest_lab["Close"] / prior_lab["Close"]) - 1) * 100 if prior_lab["Close"] else 0
        rsi_lab = float(latest_lab["RSI14"])
        rsi_label = "Upper momentum zone" if rsi_lab >= 70 else "Lower momentum zone" if rsi_lab <= 30 else "Mid-range momentum"
        macd_state = "Positive momentum spread" if latest_lab["MACD"] > latest_lab["MACD_SIGNAL"] else "Negative momentum spread"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latest Close", f"{latest_lab['Close']:.6f}", f"{move_lab:+.3f}%")
        m2.metric("RSI · 14", f"{rsi_lab:.1f}", rsi_label)
        m3.metric("MACD State", "Above signal" if latest_lab["MACD"] > latest_lab["MACD_SIGNAL"] else "Below signal", macd_state)
        m4.metric("ATR · 14", f"{latest_lab['ATR14']:.6f}", "Average candle range")

        lab_tabs = st.tabs(["PRICE STRUCTURE", "MOMENTUM", "VOLATILITY", "DATA"])
        with lab_tabs[0]:
            fig_lab = go.Figure()
            fig_lab.add_trace(go.Candlestick(x=lab_df["Date"], open=lab_df["Open"], high=lab_df["High"], low=lab_df["Low"], close=lab_df["Close"], name="OHLC", increasing_line_color="#36d399", decreasing_line_color="#fb7185"))
            fig_lab.add_trace(go.Scatter(x=lab_df["Date"], y=lab_df["EMA20"], name="EMA 20", line=dict(color="#f5bd55", width=1.6)))
            fig_lab.add_trace(go.Scatter(x=lab_df["Date"], y=lab_df["EMA50"], name="EMA 50", line=dict(color="#7c9cff", width=1.6)))
            fig_lab.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,17,29,.6)", height=470, margin=dict(l=8,r=8,t=25,b=8), xaxis_rangeslider_visible=False, hovermode="x unified", legend=dict(orientation="h", y=1.08), font=dict(color="#aab9ce"), xaxis=dict(showgrid=False), yaxis=dict(side="right",gridcolor="#1d2b42"))
            st.plotly_chart(fig_lab, use_container_width=True, config={"displaylogo":False,"scrollZoom":True})
            st.caption("EMA overlays are descriptive trend references, not standalone entry instructions.")
        with lab_tabs[1]:
            mom = go.Figure()
            mom.add_trace(go.Scatter(x=lab_df["Date"], y=lab_df["RSI14"], name="RSI 14", line=dict(color="#56d7e8", width=2)))
            mom.add_hrect(y0=70, y1=100, fillcolor="#fb7185", opacity=.08, line_width=0)
            mom.add_hrect(y0=0, y1=30, fillcolor="#36d399", opacity=.08, line_width=0)
            mom.add_hline(y=50, line_dash="dot", line_color="#8194ad")
            mom.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,17,29,.6)", height=330, yaxis=dict(range=[0,100], gridcolor="#1d2b42"), xaxis=dict(showgrid=False), margin=dict(l=8,r=8,t=25,b=8))
            st.plotly_chart(mom, use_container_width=True, config={"displaylogo":False})
            mac = go.Figure()
            mac.add_trace(go.Scatter(x=lab_df["Date"], y=lab_df["MACD"], name="MACD", line=dict(color="#56d7e8", width=2)))
            mac.add_trace(go.Scatter(x=lab_df["Date"], y=lab_df["MACD_SIGNAL"], name="Signal", line=dict(color="#f5bd55", width=1.5)))
            mac.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,17,29,.6)", height=300, margin=dict(l=8,r=8,t=25,b=8), xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#1d2b42"))
            st.plotly_chart(mac, use_container_width=True, config={"displaylogo":False})
        with lab_tabs[2]:
            vol = go.Figure()
            vol.add_trace(go.Bar(x=lab_df["Date"], y=lab_df["ATR14"], name="ATR 14", marker_color="#5795ff"))
            vol.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,17,29,.6)", height=360, margin=dict(l=8,r=8,t=25,b=8), xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#1d2b42"))
            st.plotly_chart(vol, use_container_width=True, config={"displaylogo":False})
            st.write("ATR here is a simple rolling average of candle high-low range, used as a descriptive volatility proxy.")
        with lab_tabs[3]:
            st.dataframe(lab_df[["Date","Open","High","Low","Close","EMA20","EMA50","RSI14","MACD","MACD_SIGNAL","ATR14"]].tail(100), use_container_width=True, hide_index=True)
            st.download_button("Download indicator dataset (CSV)", lab_df.to_csv(index=False).encode("utf-8"), file_name=f"{lab_market.replace('/','_')}_market_lab.csv", mime="text/csv", use_container_width=True)
        st.info("Research tool only: RSI, MACD, EMA and ATR can lag, produce false readings and should not be treated as guaranteed forecasts.")


# =========================================================
# STRATEGY BACKTEST - HISTORICAL EDUCATIONAL SIMULATION
# =========================================================

elif page == "Strategy Backtest":
    st.markdown('<p class="section-label">QUANT RESEARCH / HISTORICAL SIMULATION</p>', unsafe_allow_html=True)
    st.subheader("Strategy Backtest Lab")
    st.caption("A simple EMA crossover research test on fetched historical candles. Signals are shifted by one candle to avoid using a candle before it closes. This is a learning simulation, not a live signal.")

    bt_market = st.selectbox("Instrument", available, key="backtest_market")
    bt_df = prepare_data(results[bt_market]["data"]).copy()
    if len(bt_df) < 30:
        st.warning("At least 30 valid candles are needed for this backtest.")
    else:
        controls = st.columns(4)
        with controls[0]:
            fast_ema = st.number_input("Fast EMA", min_value=2, max_value=100, value=12, step=1)
        with controls[1]:
            slow_ema = st.number_input("Slow EMA", min_value=3, max_value=250, value=26, step=1)
        with controls[2]:
            fee_pct = st.number_input("Cost per position change (%)", min_value=0.0, max_value=1.0, value=0.02, step=0.01, format="%.3f")
        with controls[3]:
            starting_equity = st.number_input("Starting virtual equity", min_value=100.0, max_value=10000000.0, value=10000.0, step=500.0)

        if fast_ema >= slow_ema:
            st.warning("Fast EMA must be smaller than Slow EMA.")
        else:
            bt_df["EMA_FAST"] = bt_df["Close"].ewm(span=int(fast_ema), adjust=False).mean()
            bt_df["EMA_SLOW"] = bt_df["Close"].ewm(span=int(slow_ema), adjust=False).mean()
            bt_df["SIGNAL_RAW"] = (bt_df["EMA_FAST"] > bt_df["EMA_SLOW"]).astype(int)
            bt_df["POSITION"] = bt_df["SIGNAL_RAW"].shift(1).fillna(0)
            bt_df["ASSET_RETURN"] = bt_df["Close"].pct_change().fillna(0)
            bt_df["TURNOVER"] = bt_df["POSITION"].diff().abs().fillna(bt_df["POSITION"].abs())
            bt_df["STRATEGY_RETURN"] = bt_df["POSITION"] * bt_df["ASSET_RETURN"] - (bt_df["TURNOVER"] * (float(fee_pct) / 100.0))
            bt_df["EQUITY"] = float(starting_equity) * (1 + bt_df["STRATEGY_RETURN"]).cumprod()
            bt_df["BUY_HOLD"] = float(starting_equity) * (1 + bt_df["ASSET_RETURN"]).cumprod()
            bt_df["PEAK"] = bt_df["EQUITY"].cummax()
            bt_df["DRAWDOWN"] = (bt_df["EQUITY"] / bt_df["PEAK"]) - 1
            trade_changes = bt_df["POSITION"].diff().fillna(bt_df["POSITION"]).abs()
            entries = int(((bt_df["POSITION"] == 1) & (bt_df["POSITION"].shift(1).fillna(0) == 0)).sum())
            exits = int(((bt_df["POSITION"] == 0) & (bt_df["POSITION"].shift(1).fillna(0) == 1)).sum())
            total_return = (bt_df["EQUITY"].iloc[-1] / float(starting_equity) - 1) * 100
            buy_hold_return = (bt_df["BUY_HOLD"].iloc[-1] / float(starting_equity) - 1) * 100
            max_dd = float(bt_df["DRAWDOWN"].min()) * 100
            exposure = float(bt_df["POSITION"].mean()) * 100
            active = bt_df.loc[bt_df["POSITION"] == 1, "STRATEGY_RETURN"]
            win_rate = float((active > 0).mean() * 100) if len(active) else 0.0

            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Strategy Return", f"{total_return:+.2f}%")
            m2.metric("Buy & Hold", f"{buy_hold_return:+.2f}%")
            m3.metric("Max Drawdown", f"{max_dd:.2f}%")
            m4.metric("Entry Events", f"{entries}")
            m5.metric("Market Exposure", f"{exposure:.1f}%")

            equity_fig = go.Figure()
            equity_fig.add_trace(go.Scatter(x=bt_df["Date"], y=bt_df["EQUITY"], name="EMA strategy", line=dict(color="#56d7e8", width=2.4), fill="tozeroy", fillcolor="rgba(86,215,232,.07)"))
            equity_fig.add_trace(go.Scatter(x=bt_df["Date"], y=bt_df["BUY_HOLD"], name="Buy & hold benchmark", line=dict(color="#f5bd55", width=1.5, dash="dot")))
            equity_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,17,29,.55)", height=390, margin=dict(l=8,r=8,t=35,b=8), hovermode="x unified", legend=dict(orientation="h",y=1.1), font=dict(color="#aab9ce"), xaxis=dict(showgrid=False), yaxis=dict(side="right",gridcolor="#1d2b42",title="Virtual equity"))
            st.plotly_chart(equity_fig, use_container_width=True, config={"displaylogo":False,"scrollZoom":True})

            detail_left, detail_right = st.columns([1.3,1])
            with detail_left:
                st.markdown("#### Signal & EMA structure")
                price_fig = go.Figure()
                price_fig.add_trace(go.Scatter(x=bt_df["Date"],y=bt_df["Close"],name="Close",line=dict(color="#dce8f8",width=1.4)))
                price_fig.add_trace(go.Scatter(x=bt_df["Date"],y=bt_df["EMA_FAST"],name=f"EMA {int(fast_ema)}",line=dict(color="#36d399",width=1.5)))
                price_fig.add_trace(go.Scatter(x=bt_df["Date"],y=bt_df["EMA_SLOW"],name=f"EMA {int(slow_ema)}",line=dict(color="#f5bd55",width=1.5)))
                price_fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(9,17,29,.55)",height=340,margin=dict(l=8,r=8,t=30,b=8),hovermode="x unified",legend=dict(orientation="h",y=1.1),font=dict(color="#aab9ce"),xaxis=dict(showgrid=False),yaxis=dict(side="right",gridcolor="#1d2b42"))
                st.plotly_chart(price_fig,use_container_width=True,config={"displaylogo":False})
            with detail_right:
                st.markdown("#### Simulation diagnostics")
                st.metric("Closed / Open Entries", f"{min(entries, exits)} / {max(entries-exits,0)}")
                st.metric("Winning In-Market Candles", f"{win_rate:.1f}%")
                st.metric("Fee Assumption", f"{float(fee_pct):.3f}%")
                st.metric("Candles Tested", f"{len(bt_df):,}")
                st.caption("Win percentage counts profitable in-market candles, not completed trades. Slippage, spreads, financing, liquidity and execution delays are not modeled.")

            with st.expander("View backtest data table"):
                view_cols = ["Date","Close","EMA_FAST","EMA_SLOW","POSITION","STRATEGY_RETURN","EQUITY","DRAWDOWN"]
                st.dataframe(bt_df[view_cols].tail(250),use_container_width=True,hide_index=True)
                st.download_button("Download backtest CSV",bt_df[view_cols].to_csv(index=False).encode("utf-8"),file_name=f"{bt_market.replace('/','_')}_ema_backtest.csv",mime="text/csv",use_container_width=True)

            st.info("Historical results are sensitive to the selected date range, timeframe, costs and market regime. A simple EMA crossover can underperform and should not be treated as a prediction or recommendation.")


# =========================================================
# COMMAND CENTER - ADVANCED MARKET OVERVIEW
# =========================================================

elif page == "Command Center":
    st.markdown('<p class="section-label">LIVE RESEARCH SNAPSHOT</p>', unsafe_allow_html=True)
    st.subheader("Global Market Command Center")
    st.caption("A consolidated view of your connected market-data and analysis agents. Values reflect the latest fetched dataset, not an exchange-certified live feed.")

    # Market matrix
    market_columns = st.columns(min(3, len(available)))
    for index, market in enumerate(available):
        item = results[market]
        technical = item.get("technical", {})
        frame = prepare_data(item.get("data"))
        latest_price = technical.get("price", frame["Close"].iloc[-1] if not frame.empty else "N/A") if isinstance(technical, dict) else "N/A"
        trend = str(technical.get("trend", "UNAVAILABLE")) if isinstance(technical, dict) else "UNAVAILABLE"
        previous_price = frame["Close"].iloc[-2] if len(frame) > 1 else None
        current_price = frame["Close"].iloc[-1] if not frame.empty else None
        change_pct = ((current_price / previous_price) - 1) * 100 if previous_price not in (None, 0) and current_price is not None else None
        with market_columns[index % len(market_columns)]:
            st.metric(market, str(latest_price), f"{change_pct:+.3f}% latest candle" if change_pct is not None else trend)
            st.caption(f"Agent trend: {trend}")

    st.divider()
    selector_col, status_col = st.columns([2, 1])
    with selector_col:
        command_market = st.selectbox("Focus market", available, key="command_center_market")
    with status_col:
        st.markdown('<div class="intel-card"><div class="intel-kicker">SYSTEM MODE</div><div class="intel-value" style="font-size:18px;color:#36d399">PAPER / RESEARCH</div><div class="intel-sub">No live broker execution</div></div>', unsafe_allow_html=True)

    focus = results[command_market]
    focus_df = prepare_data(focus["data"])
    focus_smc = focus.get("smc", {})
    if not focus_df.empty:
        latest = focus_df.iloc[-1]
        previous = focus_df.iloc[-2] if len(focus_df) > 1 else latest
        candle_change = ((latest["Close"] / previous["Close"]) - 1) * 100 if previous["Close"] else 0
        avg_range = (focus_df["High"] - focus_df["Low"]).tail(14).mean()
        ema20 = focus_df["Close"].ewm(span=20, adjust=False).mean().iloc[-1]
        ema50 = focus_df["Close"].ewm(span=50, adjust=False).mean().iloc[-1]
        trend_state = "ABOVE EMA 20 / 50" if latest["Close"] > ema20 and latest["Close"] > ema50 else "BELOW EMA 20 / 50" if latest["Close"] < ema20 and latest["Close"] < ema50 else "MIXED EMA STRUCTURE"
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Last Close", f"{latest['Close']:.6f}", f"{candle_change:+.3f}%")
        k2.metric("14-Candle Avg Range", f"{avg_range:.6f}")
        k3.metric("EMA Structure", trend_state)
        k4.metric("SMC Events", len(focus_smc.get("bos", [])) + len(focus_smc.get("order_blocks", [])))

        chart = go.Figure()
        chart.add_trace(go.Candlestick(x=focus_df["Date"], open=focus_df["Open"], high=focus_df["High"], low=focus_df["Low"], close=focus_df["Close"], name="Price", increasing_line_color="#36d399", decreasing_line_color="#fb7185"))
        chart.add_trace(go.Scatter(x=focus_df["Date"], y=focus_df["Close"].ewm(span=20, adjust=False).mean(), name="EMA 20", line=dict(color="#f5bd55", width=1.5)))
        chart.add_trace(go.Scatter(x=focus_df["Date"], y=focus_df["Close"].ewm(span=50, adjust=False).mean(), name="EMA 50", line=dict(color="#7c9cff", width=1.5)))
        chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,17,29,.6)", height=490, margin=dict(l=8,r=8,t=35,b=8), xaxis_rangeslider_visible=False, hovermode="x unified", legend=dict(orientation="h",y=1.08), font=dict(color="#aab9ce"), xaxis=dict(showgrid=False), yaxis=dict(side="right",gridcolor="#1d2b42"))
        st.plotly_chart(chart, use_container_width=True, config={"displaylogo":False,"scrollZoom":True})

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("#### Agent Intelligence Matrix")
            tech = focus.get("technical", {})
            risk_data = focus.get("risk", {})
            agent_rows = [
                {"AGENT": "Technical Intelligence", "STATUS": "READY" if isinstance(tech, dict) and "error" not in tech else "CHECK", "OUTPUT": str(tech.get("trend", "N/A")) if isinstance(tech, dict) else "N/A"},
                {"AGENT": "Risk Monitor", "STATUS": "READY" if isinstance(risk_data, dict) and risk_data.get("status") == "OK" else "CHECK", "OUTPUT": str(risk_data.get("risk_level", "N/A")) if isinstance(risk_data, dict) else "N/A"},
                {"AGENT": "SMC Structure", "STATUS": "READY" if focus_smc else "CHECK", "OUTPUT": f"{len(focus_smc.get('bos', []))} BOS / {len(focus_smc.get('order_blocks', []))} OB"},
                {"AGENT": "News Intelligence", "STATUS": "READY" if focus.get("news") else "NO ARTICLES", "OUTPUT": f"{len(focus.get('news', []))} articles"},
            ]
            st.dataframe(pd.DataFrame(agent_rows), use_container_width=True, hide_index=True)
        with right:
            st.markdown("#### Structure Snapshot")
            st.metric("Bullish / Bearish BOS", f"{sum(1 for x in focus_smc.get('bos', []) if 'BULLISH' in x.get('type',''))} / {sum(1 for x in focus_smc.get('bos', []) if 'BEARISH' in x.get('type',''))}")
            st.metric("Order Blocks", len(focus_smc.get("order_blocks", [])))
            st.metric("Supply / Demand", f"{sum(1 for x in focus_smc.get('zones', []) if x.get('type') == 'SUPPLY')} / {sum(1 for x in focus_smc.get('zones', []) if x.get('type') == 'DEMAND')}")

        with st.expander("Data quality & research notes"):
            st.write(f"Rows available: {len(focus_df):,}")
            st.write(f"Latest candle timestamp: {focus_df['Date'].iloc[-1]}")
            st.write("This command center summarizes the existing Python agents and historical OHLC data. It does not generate guaranteed forecasts or trading signals.")
    else:
        st.warning("No valid OHLC data is available for this market.")


# =========================================================
# OVERVIEW
# =========================================================

elif page == "Overview":
    st.subheader("Market Overview")
    cols = st.columns(3)

    for i, market in enumerate(available[:3]):
        item = results[market]
        technical = item["technical"]

        with cols[i]:
            if isinstance(technical, dict) and "error" not in technical:
                st.metric(
                    market,
                    str(technical.get("price", "N/A")),
                    str(technical.get("trend", "Unknown"))
                )
            else:
                st.metric(market, "Unavailable", "No analysis")

    st.divider()

    selected_market = st.selectbox(
        "Market Performance",
        available,
        key="overview_market"
    )

    item = results[selected_market]
    analysis = item["smc"]

    fig = create_smc_chart(item["data"], selected_market, analysis)

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("AI Intelligence Summary")
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("BOS Events", len(analysis["bos"]))
    c2.metric("Order Blocks", len(analysis["order_blocks"]))

    supply_count = sum(
        1 for zone in analysis["zones"]
        if zone["type"] == "SUPPLY"
    )
    demand_count = sum(
        1 for zone in analysis["zones"]
        if zone["type"] == "DEMAND"
    )

    c3.metric("Supply Zones", supply_count)
    c4.metric("Demand Zones", demand_count)


# =========================================================
# AI CHART ANALYSIS - IMPORTANT ZONE INTELLIGENCE
# =========================================================

elif page == "AI Chart Analysis":
    st.subheader("AI Smart Money Analysis")

    selected_market = st.selectbox(
        "Select AI Analysis Market",
        available,
        key="smc_market"
    )

    df = results[selected_market]["data"]

    max_zones = st.slider(
        "Maximum Important Zones",
        min_value=1,
        max_value=20,
        value=8
    )

    try:
        with st.spinner(
            "Master AI Engine is analyzing important market zones..."
        ):
            analysis = run_full_analysis(df)

            fig, important_zones = create_important_zone_chart(
                df=df,
                analysis=analysis,
                market=selected_market,
                max_zones=max_zones
            )

        if fig is not None:
            st.success("Important Zone Analysis Completed")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Chart data unavailable.")

        st.divider()
        st.subheader("Smart Money Intelligence")

        bos_count = len(analysis.get("bos", []))
        ob_count = len(analysis.get("order_blocks", []))
        sd_count = len(
            analysis.get("supply_demand", analysis.get("zones", []))
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("BOS Events", bos_count)
        c2.metric("Order Blocks", ob_count)
        c3.metric("Supply/Demand Zones", sd_count)

        st.divider()
        st.subheader("Important Zones Ranking")

        if not important_zones.empty:
            st.dataframe(
                important_zones,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No valid important zones found.")

        st.divider()
        st.subheader("Market Participation Research")
        st.caption(
            "Historical price interaction research — "
            "not a live count of traders or orders."
        )

        if not important_zones.empty:
            top_zone = important_zones.iloc[0]

            st.markdown("### Most Relevant Historical Zone")
            st.write("**Zone Type:**", top_zone["Zone Type"])
            st.write("**Upper Price:**", top_zone["Upper Price"])
            st.write("**Lower Price:**", top_zone["Lower Price"])
            st.write(
                "**Research Score:**",
                str(top_zone["Research Score"]) + "/100"
            )
            st.write(
                "**Historical Retests:**",
                top_zone["Historical Retests"]
            )

            st.info(
                "This zone ranks highest under the current historical "
                "relevance model. It does not confirm that more traders "
                "are entering here or predict a future price reaction."
            )

            st.markdown("### Zone-wise Research")

            for _, zone in important_zones.iterrows():
                with st.expander(
                    str(zone["Zone Type"]) +
                    " | Score: " +
                    str(zone["Research Score"])
                ):
                    st.write(
                        "Price Range:",
                        zone["Lower Price"],
                        "-",
                        zone["Upper Price"]
                    )
                    st.write(
                        "Historical Retests:",
                        zone["Historical Retests"]
                    )
                    st.write("Created At:", zone["Created At"])
        else:
            st.info(
                "There are not enough valid zones "
                "for historical interaction research."
            )

        with st.expander("Full Master Analysis Output"):
            st.write(analysis)

    except Exception as error:
        st.error(f"Important Zone Analysis Error: {error}")
        st.exception(error)


# =========================================================
# TRADINGVIEW TERMINAL
# =========================================================

elif page == "TradingView Terminal":
    st.subheader("TradingView Interactive Terminal")

    col1, col2 = st.columns(2)

    with col1:
        selected_market = st.selectbox(
            "Select Market",
            list(MARKET_SYMBOLS.keys()),
            key="tv_market"
        )

    with col2:
        timeframe = st.selectbox(
            "Select Timeframe",
            list(TIMEFRAMES.keys()),
            index=2,
            key="tv_timeframe"
        )

    st.divider()
    st.markdown(f"### {selected_market}")

    tradingview_chart(
        MARKET_SYMBOLS[selected_market],
        TIMEFRAMES[timeframe]
    )

    st.info(
        "TradingView uses its own market data source. "
        "Custom Python SMC analysis is available in AI Chart Analysis. "
        "This terminal is for chart research and educational use."
    )


# =========================================================
# TECHNICAL ANALYSIS
# =========================================================

elif page == "Technical Analysis":
    st.subheader("Technical Intelligence")

    selected_market = st.selectbox(
        "Select Market",
        available,
        key="technical_market"
    )

    technical = results[selected_market]["technical"]

    if isinstance(technical, dict) and "error" not in technical:
        c1, c2, c3 = st.columns(3)
        c1.metric("Trend", str(technical.get("trend", "N/A")))
        c2.metric("EMA 20", str(technical.get("ema20", "N/A")))
        c3.metric("EMA 50", str(technical.get("ema50", "N/A")))

        c1, c2, c3 = st.columns(3)
        c1.metric("FVG", str(technical.get("fvg", "N/A")))
        c2.metric("Liquidity", str(technical.get("liquidity", "N/A")))
        c3.metric("Price", str(technical.get("price", "N/A")))
    else:
        st.warning("Technical analysis unavailable.")

    with st.expander("Full Technical Agent Output"):
        st.json(technical)


# =========================================================
# RISK MONITOR
# =========================================================

elif page == "Risk Monitor":
    st.subheader("Market Risk Monitor")

    selected_market = st.selectbox(
        "Select Market",
        available,
        key="risk_market"
    )

    risk = results[selected_market]["risk"]

    if not isinstance(risk, dict) or risk.get("status") != "OK":
        st.warning("Risk data unavailable.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Level", risk.get("risk_level", "N/A"))
        c2.metric("ATR", risk.get("atr", "N/A"))
        c3.metric("ATR %", risk.get("atr_percent", "N/A"))

        c1, c2, c3 = st.columns(3)
        c1.metric("Volatility", risk.get("volatility", "N/A"))
        c2.metric(
            "Historical Drawdown",
            str(risk.get("max_drawdown", "N/A")) + "%"
        )
        c3.metric("Volatility Ratio", risk.get("volatility_ratio", "N/A"))

        with st.expander("Risk Calculation Details"):
            st.json(risk)


# =========================================================
# PROFESSIONAL NEWS INTELLIGENCE
# =========================================================

elif page == "News Intelligence":
    st.subheader("Global Market News Intelligence")
    st.caption("Economic News Analysis | Market Sentiment | Event Impact")

    selected_market = st.selectbox(
        "Select Market",
        available,
        key="news_market"
    )

    news = results[selected_market]["news"]

    # Backward-compatible handling if an agent returns a wrapper dictionary.
    if isinstance(news, dict):
        news = news.get("articles", [])

    if not news:
        st.info("No news available. Click REFRESH ALL DATA to fetch the latest feed.")
    else:
        # =================================================
        # MARKET NEWS OVERVIEW
        # =================================================
        bullish_count = sum(
            1 for article in news
            if article.get("bias") == "POTENTIALLY BULLISH"
        )
        bearish_count = sum(
            1 for article in news
            if article.get("bias") == "POTENTIALLY BEARISH"
        )
        neutral_count = len(news) - bullish_count - bearish_count
        high_impact_count = sum(
            1 for article in news
            if article.get("impact") == "HIGH"
        )

        confidence_values = []
        for article in news:
            try:
                confidence_values.append(
                    max(0, min(100, float(article.get("confidence", 0))))
                )
            except (TypeError, ValueError):
                continue

        average_confidence = (
            round(sum(confidence_values) / len(confidence_values))
            if confidence_values else 0
        )

        if bullish_count > bearish_count:
            overall_bias = "BULLISH NEWS LEAN"
        elif bearish_count > bullish_count:
            overall_bias = "BEARISH NEWS LEAN"
        else:
            overall_bias = "MIXED / NEUTRAL"

        st.divider()
        st.markdown("### Market News Overview")

        metric_cols = st.columns(4)
        metric_cols[0].metric("Total News", len(news))
        metric_cols[1].metric("High Impact", high_impact_count)
        metric_cols[2].metric("Avg. Confidence", f"{average_confidence}/100")
        metric_cols[3].metric("Neutral / Unclear", neutral_count)

        if overall_bias == "BULLISH NEWS LEAN":
            st.success(overall_bias)
        elif overall_bias == "BEARISH NEWS LEAN":
            st.error(overall_bias)
        else:
            st.info(overall_bias)

        st.caption(
            "News bias is a headline-based heuristic, not a price prediction. "
            "Confidence is not a calibrated probability of market movement."
        )
        st.divider()

        # =================================================
        # NEWS FILTERS
        # =================================================
        st.markdown("### News Feed")
        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            bias_filter = st.selectbox(
                "Filter by Bias",
                [
                    "All",
                    "POTENTIALLY BULLISH",
                    "POTENTIALLY BEARISH",
                    "NEUTRAL / MIXED",
                    "NEUTRAL / UNCLEAR"
                ],
                key="news_bias_filter"
            )

        with filter_col2:
            impact_filter = st.selectbox(
                "Filter by Impact",
                ["All", "HIGH", "MEDIUM", "LOW"],
                key="news_impact_filter"
            )

        filtered_news = []
        for article in news:
            article_bias = article.get("bias", "NEUTRAL / UNCLEAR")
            article_impact = article.get("impact", "UNKNOWN")

            # Old-format articles remain visible under All filters.
            if bias_filter != "All" and article_bias != bias_filter:
                continue
            if impact_filter != "All" and article_impact != impact_filter:
                continue
            filtered_news.append(article)

        st.caption(f"Showing {len(filtered_news)} of {len(news)} articles")

        # =================================================
        # NEWS CARDS + HINGLISH QUICK SUMMARIES
        # =================================================
        # Native Streamlit expanders provide the arrow interaction. This CSS
        # adds a soft floating/slide-in effect when a summary is opened.
        st.markdown("""
        <style>
        @keyframes newsSummaryFloat {
            0% { opacity:0; transform:translateY(13px) scale(.985); filter:blur(2px); }
            100% { opacity:1; transform:translateY(0) scale(1); filter:blur(0); }
        }
        div[data-testid="stExpander"]:has(summary) {
            border:1px solid rgba(86,215,232,.24);
            border-radius:13px;
            background:linear-gradient(135deg,rgba(15,35,57,.92),rgba(9,23,40,.96));
            box-shadow:0 8px 24px rgba(0,0,0,.13);
            transition:border-color .22s ease, box-shadow .22s ease, transform .22s ease;
        }
        div[data-testid="stExpander"]:has(summary):hover {
            border-color:rgba(86,215,232,.58);
            box-shadow:0 12px 30px rgba(0,0,0,.22),0 0 18px rgba(86,215,232,.08);
            transform:translateY(-2px);
        }
        div[data-testid="stExpander"] details[open] > div {
            animation:newsSummaryFloat .38s cubic-bezier(.2,.75,.25,1) both;
        }
        @media(prefers-reduced-motion:reduce) {
            div[data-testid="stExpander"] details[open] > div { animation:none!important; }
        }
        </style>
        """, unsafe_allow_html=True)

        for index, article in enumerate(filtered_news):
            headline = html.escape(str(article.get("headline", "No headline")))
            bias = str(article.get("bias", "NEUTRAL / UNCLEAR"))
            classification = str(article.get("classification", "UNCLASSIFIED"))
            impact = str(article.get("impact", "UNKNOWN"))
            event = str(article.get("event", "General Economic News"))
            freshness = str(article.get("freshness", "Unknown"))
            date = html.escape(str(article.get("date", "Date unavailable")))
            source = html.escape(str(article.get("source", "Unknown source")))
            reasons = article.get("reasons", [])

            try:
                confidence = max(0, min(100, int(float(article.get("confidence", 0)))))
            except (TypeError, ValueError):
                confidence = 0

            if bias == "POTENTIALLY BULLISH":
                bias_color = "#22c55e"
            elif bias == "POTENTIALLY BEARISH":
                bias_color = "#ef4444"
            else:
                bias_color = "#94a3b8"

            if impact == "HIGH":
                impact_color = "#ef4444"
            elif impact == "MEDIUM":
                impact_color = "#f59e0b"
            else:
                impact_color = "#22c55e"

            safe_bias = html.escape(bias)
            safe_impact = html.escape(impact)
            safe_event = html.escape(event)
            safe_freshness = html.escape(freshness)
            safe_market = html.escape(str(selected_market))

            # dedent prevents Streamlit from interpreting the HTML as a code block.
            news_card_html = textwrap.dedent(f"""                <div style="background:#111c30;border:1px solid #263954;border-radius:12px;padding:18px;margin:14px 0 8px 0;">
                    <div style="color:#94a3b8;font-size:11px;letter-spacing:1px;margin-bottom:10px;">
                        NEWS REPORT #{index + 1} &nbsp; | &nbsp; {safe_market}
                    </div>
                    <div style="color:#f1f5f9;font-size:17px;font-weight:700;line-height:1.5;">
                        {headline}
                    </div>
                    <hr style="border:0;border-top:1px solid #263954;margin:15px 0;">
                    <div style="display:flex;flex-wrap:wrap;gap:9px;">
                        <span style="background:#17283c;color:{bias_color};padding:7px 10px;border-radius:6px;font-size:12px;font-weight:700;">{safe_bias}</span>
                        <span style="background:#17283c;color:{impact_color};padding:7px 10px;border-radius:6px;font-size:12px;font-weight:700;">IMPACT: {safe_impact}</span>
                        <span style="background:#17283c;color:#93c5fd;padding:7px 10px;border-radius:6px;font-size:12px;">{safe_event}</span>
                        <span style="background:#17283c;color:#cbd5e1;padding:7px 10px;border-radius:6px;font-size:12px;">{safe_freshness}</span>
                    </div>
                    <div style="color:#cbd5e1;font-size:13px;margin-top:15px;">Confidence Score: <b>{confidence}/100</b></div>
                    <div style="background:#263954;height:7px;border-radius:10px;margin-top:7px;overflow:hidden;">
                        <div style="background:#38bdf8;width:{confidence}%;height:7px;border-radius:10px;"></div>
                    </div>
                    <div style="color:#94a3b8;font-size:12px;margin-top:13px;">
                        Source: {source}<br>Published: {date}
                    </div>
                </div>
            """).strip()

            st.markdown(news_card_html, unsafe_allow_html=True)

            # Build a grounded, WhatsApp-style Hinglish summary from fields
            # already supplied by the news feed/agent. Never invent missing facts.
            raw_headline = str(article.get("headline", "News headline unavailable")).strip()
            raw_description = str(
                article.get("summary")
                or article.get("description")
                or article.get("snippet")
                or article.get("content")
                or ""
            ).strip()
            raw_reasons = article.get("reasons", [])
            if isinstance(raw_reasons, str):
                raw_reasons = [raw_reasons]
            if not isinstance(raw_reasons, (list, tuple)):
                raw_reasons = []

            # Avoid showing empty/placeholder feed fields as factual detail.
            raw_description = " ".join(raw_description.split())
            raw_headline = " ".join(raw_headline.split())
            hinglish_summary = (
                f"Is news ka simple matlab: {raw_description}"
                if raw_description
                else f"Headline ke according, {raw_headline}. Feed mein detailed article text nahi mila, isliye ye quick summary headline aur available analysis par based hai."
            )

            if bias == "POTENTIALLY BULLISH":
                bias_explain = (
                    f"News agent ne {selected_market} ke liye potentially bullish tag diya hai. "
                    "Matlab news ka tone market ke favour mein ho sakta hai, but price ka up jana confirm nahi hai."
                )
            elif bias == "POTENTIALLY BEARISH":
                bias_explain = (
                    f"News agent ne {selected_market} ke liye potentially bearish tag diya hai. "
                    "Matlab news ka tone market par pressure create kar sakta hai, but price ka down jana confirm nahi hai."
                )
            else:
                bias_explain = (
                    f"Is news ka {selected_market} par clear bullish ya bearish direction abhi establish nahi hai. "
                    "Market reaction mixed ya limited ho sakta hai."
                )

            with st.expander("⌄  WhatsApp Style Summary — Hinglish mein samjho", expanded=False):
                st.markdown("**📰 Simple Summary**")
                st.write(hinglish_summary)

                if raw_reasons:
                    st.markdown("**🔎 News agent ne ye points notice kiye:**")
                    for reason in raw_reasons[:5]:
                        st.write(f"• {str(reason)}")

                st.markdown("**📊 Market par possible meaning**")
                st.write(bias_explain)
                st.caption(
                    f"Impact: {impact} · Event: {event}. Ye automated headline/feed-based explanation hai, "
                    "guaranteed market prediction nahi. Full article text unavailable ho to summary limited reh sakti hai."
                )

            # One-click concise AI briefing for this individual news item.
            news_brief_key = f"news_voice_brief_{selected_market}_{index}"
            if st.button("✦  AI se important points summarize + voice", key=f"news_brief_btn_{selected_market}_{index}", use_container_width=True):
                with st.spinner("Headline, available details aur market impact summarize ho raha hai..."):
                    st.session_state[news_brief_key] = summarize_news_brief(
                        selected_market, raw_headline, raw_description, bias, impact,
                        event, source, date, raw_reasons[:5]
                    )
            if st.session_state.get(news_brief_key):
                with st.expander("🎧 AI News Briefing — 3 important points", expanded=True):
                    st.write(st.session_state[news_brief_key])
                    render_voice_player(
                        st.session_state[news_brief_key],
                        key=f"news_voice_{selected_market}_{index}",
                        label="🔊 Natural voice mein news suno"
                    )
                    st.caption("Briefing sirf feed mein available headline/details par based hai; full article unavailable ho sakta hai.")

            news_ai_key = f"news_ai_answer_{selected_market}_{index}"
            if st.button("✦  Ask AI about this news", key=f"ask_news_ai_{selected_market}_{index}", use_container_width=True):
                news_prompt = (
                    f"Is news ko simple Hinglish mein deeply explain karo.\n"
                    f"Market: {selected_market}\nHeadline: {raw_headline}\n"
                    f"Description: {raw_description or 'Not provided in feed'}\n"
                    f"News bias: {bias}\nImpact: {impact}\nEvent: {event}\n"
                    f"Source: {source}\nPublished: {date}\n"
                    "Explain: actual meaning, possible impact on this market, bullish/bearish factors, "
                    "what data/confirmation is still needed, and uncertainty. Do not invent article facts or guarantee direction."
                )
                with st.spinner("AI is researching this headline..."):
                    st.session_state[news_ai_key] = ask_gemini(news_prompt, "news")
                    if (not st.session_state.get("assistant_history") or
                            st.session_state.assistant_history[-1].get("content") != st.session_state[news_ai_key]):
                        st.session_state.assistant_history.append({"role": "user", "content": news_prompt})
                        st.session_state.assistant_history.append({
                            "role": "assistant", "content": st.session_state[news_ai_key],
                            "speech_summary": make_fallback_speech_brief(st.session_state[news_ai_key], 65)
                        })
                        st.session_state.assistant_history = st.session_state.assistant_history[-24:]
                save_assistant_chat()

            if st.session_state.get(news_ai_key):
                with st.expander("✦ AI News Intelligence — Explanation", expanded=True):
                    st.markdown(st.session_state[news_ai_key])
                    st.caption("Full explanation text ke roop mein; voice control sirf short key-points padhega.")
                    render_voice_player(
                        make_fallback_speech_brief(st.session_state[news_ai_key], 65),
                        key=f"news_ai_voice_{selected_market}_{index}",
                        label="🔊 AI explanation ka short summary suno"
                    )

            with st.expander("View News Analysis Details"):
                st.write("Classification:", classification)
                st.write("Market:", selected_market)
                st.write("Event:", event)
                st.write("Impact:", impact)
                st.write("Freshness:", freshness)
                st.write("Heuristic Score:", article.get("score", "N/A"))
                st.markdown("**Analysis Reasons**")

                if reasons:
                    for reason in reasons:
                        st.write("•", reason)
                else:
                    st.info("No specific directional reason detected.")

                st.caption(
                    "This is automated headline classification. It does not "
                    "verify the full article, market expectations, or actual price reaction."
                )

            link = article.get("link")
            if link and str(link).startswith(("https://", "http://")):
                st.link_button(
                    "Read Full Article",
                    link,
                    key=f"news_link_{selected_market}_{index}"
                )

        if not filtered_news:
            st.info("No articles match the selected filters.")


# =========================================================
# PAPER TRADING - VIRTUAL SIMULATION ONLY
# =========================================================

elif page == "Paper Trading":
    st.subheader("Virtual Paper Trading Workspace")

    st.info(
        "Educational simulation only. This section does not connect "
        "to a live broker and does not place real orders."
    )

    c1, c2 = st.columns(2)
    c1.metric(
        "Virtual Balance",
        f"${st.session_state.virtual_balance:,.2f}"
    )
    c2.metric(
        "Open Virtual Trades",
        len(st.session_state.virtual_trades)
    )

    st.divider()
    st.markdown("### Open Virtual Position")

    with st.form("paper_trade_form"):
        market = st.selectbox("Market", available)
        direction = st.selectbox("Direction", ["BUY", "SELL"])

        entry = st.number_input(
            "Entry Price",
            min_value=0.000001,
            value=1.0,
            format="%.6f"
        )

        quantity = st.number_input(
            "Virtual Quantity",
            min_value=0.01,
            value=1.0
        )

        submitted = st.form_submit_button("Open Virtual Trade")

        if submitted:
            st.session_state.virtual_trades.append({
                "market": market,
                "direction": direction,
                "entry": entry,
                "quantity": quantity
            })
            st.success("Virtual position opened.")
            st.rerun()

    st.divider()
    st.markdown("### Open Positions")

    if st.session_state.virtual_trades:
        for i, trade in enumerate(st.session_state.virtual_trades):
            with st.expander(
                f"{trade['market']} | {trade['direction']}"
            ):
                st.write("Entry:", trade["entry"])
                st.write("Quantity:", trade["quantity"])

                exit_price = st.number_input(
                    "Virtual Exit Price",
                    min_value=0.000001,
                    value=float(trade["entry"]),
                    format="%.6f",
                    key=f"exit_{i}"
                )

                if st.button("Close Virtual Position", key=f"close_{i}"):
                    if trade["direction"] == "BUY":
                        pnl = (
                            exit_price - trade["entry"]
                        ) * trade["quantity"]
                    else:
                        pnl = (
                            trade["entry"] - exit_price
                        ) * trade["quantity"]

                    st.session_state.virtual_balance += pnl
                    st.session_state.virtual_trades.pop(i)

                    st.success(f"Virtual P/L: {pnl:.4f}")
                    st.rerun()
    else:
        st.info("No open virtual positions.")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    TRADING INTELLIGENCE AI &nbsp; / &nbsp; INSTITUTIONAL RESEARCH INTERFACE<br>
    Multi-Agent Market Research • Educational Paper-Only Simulation<br>
    No Live Broker Execution &nbsp; • &nbsp; Data and analysis are informational
</div>
""", unsafe_allow_html=True)
