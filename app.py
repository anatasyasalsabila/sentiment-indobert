import html
import re
from typing import Optional

import streamlit as st

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    HAS_INDOBERT = True
except ImportError:
    HAS_INDOBERT = False

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SESSION STATE
# ==============================================================================
st.set_page_config(
    page_title="sentinotes — Deteksi Sentimen IndoBERT",
    page_icon=":material/favorite:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRESET_SAMPLES = {
    "Negatif": {
        "text": "nilainya banyak yang jelek, rata ratanya kurang",
        "rating": 1,
    },
    "Iklan": {
        "text": "lebih ke apk nonton iklan daripada nonton film",
        "rating": 1,
    },
    "Campuran": {
        "text": "makasihh viu sdh nyediain fitur nntn gratis walau bnyk iklannya",
        "rating": 3,
    },
    "Positif": {
        "text": "aplikasi bagus banget, gambar jernih dan subtitle akurat!",
        "rating": 5,
    },
}

if "preset_choice" not in st.session_state:
    st.session_state["preset_choice"] = "Negatif"
if "comment_text" not in st.session_state:
    st.session_state["comment_text"] = PRESET_SAMPLES["Negatif"]["text"]
if "selected_rating" not in st.session_state:
    st.session_state["selected_rating"] = PRESET_SAMPLES["Negatif"]["rating"]
if "use_rating" not in st.session_state:
    st.session_state["use_rating"] = True


def apply_preset_sample() -> None:
    choice = st.session_state.get("preset_choice")
    if choice in PRESET_SAMPLES:
        st.session_state["comment_text"] = PRESET_SAMPLES[choice]["text"]
        st.session_state["selected_rating"] = PRESET_SAMPLES[choice]["rating"]


# ==============================================================================
# 2. LOAD MODEL INDOBERT (CACHED AGAR CEPAT SETELAH LOAD PERTAMA)
# ==============================================================================
@st.cache_resource
def load_sentiment_model():
    if not HAS_INDOBERT:
        return None, None, {0: "Positif", 1: "Netral", 2: "Negatif"}
    model_name = "mdhugol/indonesia-bert-sentiment-classification"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    i2w = {0: "Positif", 1: "Netral", 2: "Negatif"}
    return tokenizer, model, i2w


if HAS_INDOBERT:
    with st.spinner("Memuat model AI IndoBERT (hanya saat pertama kali dibuka)..."):
        tokenizer, model, i2w = load_sentiment_model()
else:
    tokenizer, model, i2w = None, None, {0: "Positif", 1: "Netral", 2: "Negatif"}


# ==============================================================================
# 3. FUNGSI PREDIKSI SENTIMEN (PYTORCH INDOBERT + KALIBRASI BINTANG REVIEW)
# ==============================================================================
POS_WORDS = {
    "bagus", "seru", "jernih", "akurat", "good", "makasihh", "makasih", "puas",
    "mantap", "keren", "suka", "lancar", "membantu", "nice", "lengkap", "rapi",
}
NEG_WORDS = {
    "jelek", "kurang", "iklan", "iklannya", "error", "eror", "kecewa", "ganggu",
    "mengganggu", "lambat", "susah", "parah", "lemot", "keluar", "buruk", "ngebug",
}

COLOR_MAP = {
    "Positif": "#1E7F53",
    "Netral": "#6366F1",
    "Negatif": "#C8202B",
}


def _fallback_text_scores(text: str) -> dict[str, float]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    pos_hits = sum(1 for t in tokens if t in POS_WORDS)
    neg_hits = sum(1 for t in tokens if t in NEG_WORDS)
    raw_pos = 14.0 + pos_hits * 34.0
    raw_neg = 14.0 + neg_hits * 34.0
    raw_neu = 44.0 if (pos_hits > 0 and neg_hits > 0) or (pos_hits == 0 and neg_hits == 0) else 10.0
    total = raw_pos + raw_neu + raw_neg
    return {
        "Positif": raw_pos / total * 100.0,
        "Netral": raw_neu / total * 100.0,
        "Negatif": raw_neg / total * 100.0,
    }


def predict_sentiment(text: str, star_rating: Optional[float] = None):
    if model is not None and tokenizer is not None:
        subwords = tokenizer.encode(str(text), truncation=True, max_length=128)
        tensor_input = torch.LongTensor(subwords).view(1, -1)
        with torch.no_grad():
            logits = model(tensor_input)[0]
            probs = F.softmax(logits, dim=-1).squeeze().tolist()

        raw_scores = {
            "Positif": probs[0] * 100.0,
            "Netral": probs[1] * 100.0,
            "Negatif": probs[2] * 100.0,
        }
    else:
        raw_scores = _fallback_text_scores(str(text))

    scores = dict(raw_scores)

    if star_rating is not None and star_rating > 0:
        if star_rating in [1, 2]:
            scores["Negatif"] = min(99.9, scores["Negatif"] * 0.7 + 30.0)
            scores["Positif"] *= 0.3
            scores["Netral"] *= 0.5
        elif star_rating == 3:
            scores["Netral"] = min(99.9, scores["Netral"] * 0.7 + 25.0)
        elif star_rating in [4, 5]:
            scores["Positif"] = min(99.9, scores["Positif"] * 0.7 + 30.0)
            scores["Negatif"] *= 0.3
            scores["Netral"] *= 0.5

        total = sum(scores.values())
        if total > 0:
            scores = {k: (v / total) * 100.0 for k, v in scores.items()}

    predicted_label = max(scores, key=scores.get)
    confidence = scores[predicted_label]
    return predicted_label, confidence, scores, raw_scores


def generate_wordcloud(text_series, colormap: str = "Greens"):
    if not HAS_WORDCLOUD:
        return None
    combined_text = " ".join(text_series.dropna().astype(str).tolist()).strip()
    if not combined_text:
        return None
    stopwords_id = {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
        "tidak", "ga", "gak", "nggak", "aja", "juga", "sudah", "udah", "lagi", "ada",
        "bisa", "ya", "saya", "aku", "kamu", "dia", "mereka", "kita", "kami", "nya",
        "yg", "dgn", "tapi", "karena", "kalau", "kalo", "bgt", "banget", "sangat", "apk",
        "aplikasi", "aplikasinya", "sih", "lah", "dong", "deh", "dan", "atau",
    }
    return WordCloud(
        width=600,
        height=350,
        background_color="#FFFDF9",
        stopwords=stopwords_id,
        colormap=colormap,
        max_words=80,
    ).generate(combined_text)


# ==============================================================================
# 4. CUSTOM CSS — NECTAR EDITORIAL NOTEBOOK + CHERRY & BLUSH PALETTE
# ==============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Caveat:wght@600;700&family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500&display=swap');

:root {
    --wine: #6B1120;
    --wine-ink: #4A101B;
    --crimson: #C8202B;
    --blush: #FADAE2;
    --blush-soft: #FCEEF2;
    --lavender: #D6D8FF;
    --cream: #FFFBF7;
    --paper: #FFFDF9;
    --line-grid: rgba(200, 32, 43, 0.08);
    --border-soft: #E5C7CE;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--wine-ink);
}

.stApp {
    background-color: var(--cream);
    background-image:
        linear-gradient(to right, var(--line-grid) 1px, transparent 1px),
        linear-gradient(to bottom, var(--line-grid) 1px, transparent 1px);
    background-size: 24px 24px;
}

#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}

.block-container {
    max-width: 1120px;
    padding-top: 0 !important;
    padding-bottom: 2.5rem !important;
}

.nectar-nav-wrap { margin-bottom: 1.15rem; }

.nectar-nav {
    background: var(--blush);
    padding: 0.72rem 1.35rem;
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 1rem;
}

.nav-links {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--wine);
    display: flex;
    gap: 1rem;
}

.nav-links-right { justify-content: flex-end; text-align: right; }

.nav-brand {
    font-family: 'DM Sans', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    color: var(--wine);
    line-height: 1;
}

.scallop-border {
    height: 14px;
    width: 100%;
    background-image: radial-gradient(circle at 12px 0px, var(--blush) 12px, transparent 12.5px);
    background-size: 24px 14px;
    background-repeat: repeat-x;
}

.hero-area {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 1rem;
    padding: 0.3rem 0.25rem 0.9rem 0.25rem;
}

.hero-kicker {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #8A4B56;
    margin-bottom: 0.3rem;
}

.hero-heading {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.3rem;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--wine);
    margin: 0;
    line-height: 1.08;
}

.hero-sub {
    font-size: 0.92rem;
    color: #6E3B44;
    margin-top: 0.45rem;
    margin-bottom: 0;
    max-width: 580px;
    line-height: 1.5;
}

.handwritten-note {
    display: inline-flex;
    align-items: center;
    background: var(--lavender);
    color: var(--wine);
    padding: 0.42rem 0.85rem;
    border-radius: 6px;
    font-family: 'Caveat', cursive;
    font-size: 1.25rem;
    font-weight: 700;
    transform: rotate(-1.5deg);
    border: 1px solid rgba(107, 17, 32, 0.22);
}

.st-key-notebook_sheet {
    background-color: var(--crimson) !important;
    border: 2px solid var(--wine) !important;
    border-radius: 10px !important;
    padding: 1.35rem 1.45rem !important;
    margin-top: 0.35rem;
}

.st-key-paper_inner {
    background-color: var(--paper) !important;
    border: 1.5px solid var(--wine) !important;
    border-radius: 6px !important;
    padding: 0 1.35rem 1.35rem 1.35rem !important;
    overflow: hidden;
}

.punch-holes {
    margin: 0 -1.35rem 0.95rem -1.35rem;
    height: 30px;
    border-bottom: 1px dashed var(--border-soft);
    background-image: radial-gradient(circle at 18px 14px, var(--crimson) 7px, transparent 7.5px);
    background-size: 36px 30px;
    background-repeat: repeat-x;
    background-color: #FFF9F3;
}

[data-testid="stTabs"] [role="tablist"] {
    gap: 1.25rem;
    border-bottom: 1px solid var(--border-soft) !important;
    margin-bottom: 1rem !important;
}

[data-testid="stTabs"] [role="tab"] {
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: #8A4B56 !important;
    padding-bottom: 0.55rem !important;
}

[data-testid="stTabs"] [aria-selected="true"] { color: var(--wine) !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: var(--wine) !important; }

.blush-footer-strip {
    margin-top: 0.95rem;
    background: var(--blush);
    border: 1.5px solid var(--wine);
    border-radius: 8px;
    padding: 0.65rem 1rem;
    display: flex;
    justify-content: center;
    align-items: center;
    text-align: center;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--wine);
}

.stTextArea textarea {
    background: var(--cream) !important;
    border: 1.5px solid var(--border-soft) !important;
    border-radius: 6px !important;
    color: var(--wine-ink) !important;
}

.stTextArea textarea:focus {
    background: #FFFFFF !important;
    border-color: var(--wine) !important;
}

.stButton > button[kind="primary"] {
    background: var(--wine) !important;
    color: #FFFFFF !important;
    border: 1.5px solid var(--wine) !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    font-size: 0.78rem !important;
    padding: 0.62rem 1rem !important;
}

.stButton > button[kind="primary"]:hover { background: #530C18 !important; }

.nectar-result-box {
    border: 1.5px solid var(--wine);
    border-radius: 6px;
    background: #FFFFFF;
    overflow: hidden;
    margin-bottom: 0.9rem;
}

.nectar-box-head {
    background: var(--blush-soft);
    border-bottom: 1.5px solid var(--wine);
    padding: 0.6rem 0.9rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}

.nectar-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 6px;
    border: 1px solid currentColor;
}

.nectar-box-body { padding: 0.95rem 1rem; }

.conf-big {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.35rem;
    font-weight: 600;
    color: var(--wine);
    line-height: 1;
}

.kpi-table {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border: 1.5px solid var(--wine);
    border-radius: 6px;
    overflow: hidden;
    margin: 0.85rem 0 1.1rem 0;
}

.kpi-cell {
    padding: 0.85rem 0.75rem;
    text-align: center;
    border-right: 1px solid var(--wine);
    background: var(--paper);
}

.kpi-cell:last-child { border-right: none; }
.kpi-cell.dark { background: var(--wine); color: #FFFFFF; }

.kpi-cell-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.85;
}

.kpi-cell-val {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.65rem;
    font-weight: 600;
    margin-top: 0.15rem;
}

.kpi-cell-sub { font-size: 0.74rem; opacity: 0.85; }

@media (max-width: 768px) {
    .nectar-nav { grid-template-columns: 1fr; justify-items: center; gap: 0.35rem; }
    .nav-links-right { justify-content: center; text-align: center; }
    .st-key-notebook_sheet { padding: 0.75rem !important; }
    .st-key-paper_inner { padding: 0 0.8rem 0.9rem 0.8rem !important; }
    .punch-holes { margin: 0 -0.8rem 0.9rem -0.8rem; }
    .hero-heading { font-size: 1.8rem; }
    .kpi-table { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-cell:nth-child(2) { border-right: none; }
    .kpi-cell:nth-child(1), .kpi-cell:nth-child(2) { border-bottom: 1px solid var(--wine); }
}
</style>
""",
    unsafe_allow_html=True,
)


def render_html(raw: str) -> None:
    cleaned = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ==============================================================================
# 5. IKON LUCIDE SVG & KOMPONEN TAMPILAN
# ==============================================================================
LUCIDE_ICONS = {
    "pen-line": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 20h9"/><path d="M16.376 3.622a1 1 0 0 1 3.002 3.002L7.368 18.635a2 2 0 0 1-.855.506l-2.872.838a.5.5 0 0 1-.62-.62l.838-2.872a2 2 0 0 1 .506-.854z"/></svg>'
    ),
    "check-circle": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>'
    ),
    "minus-circle": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="M8 12h8"/></svg>'
    ),
    "alert-circle": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>'
    ),
    "scan-text": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<path d="M7 8h8"/><path d="M7 12h10"/><path d="M7 16h6"/></svg>'
    ),
    "alert-triangle": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
    ),
    "file-spreadsheet": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
        '<path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M8 13h2"/><path d="M14 13h2"/>'
        '<path d="M8 17h2"/><path d="M14 17h2"/></svg>'
    ),
    "bar-chart": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="12" x2="12" y1="20" y2="10"/><line x1="18" x2="18" y1="20" y2="4"/>'
        '<line x1="6" x2="6" y1="20" y2="16"/></svg>'
    ),
}


def section_heading(icon_name: str, title: str, subtitle: str = "") -> None:
    sub = f'<div style="font-size:0.8rem;color:#7D4952;margin-top:2px;">{html.escape(subtitle)}</div>' if subtitle else ""
    render_html(
        f"""
        <div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:8px;">
            <span style="color:#6B1120;padding-top:2px;">{LUCIDE_ICONS.get(icon_name, "")}</span>
            <div>
                <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.18rem;font-weight:600;color:#6B1120;line-height:1.2;">
                    {html.escape(title)}
                </div>
                {sub}
            </div>
        </div>
        """
    )


def highlight_comment_html(text: str) -> tuple[str, int, int]:
    parts = re.split(r"(\b[a-zA-Z0-9]+\b)", text)
    out = []
    pos_count = 0
    neg_count = 0
    for part in parts:
        low = part.lower()
        if low in POS_WORDS:
            pos_count += 1
            out.append(
                f'<span style="background:#D9F3E4;color:#115E3C;padding:1px 6px;'
                f'border-radius:4px;font-weight:600;">{html.escape(part)}</span>'
            )
        elif low in NEG_WORDS:
            neg_count += 1
            out.append(
                f'<span style="background:#FADAE2;color:#6B1120;padding:1px 6px;'
                f'border-radius:4px;font-weight:600;">{html.escape(part)}</span>'
            )
        else:
            out.append(html.escape(part))
    return "".join(out), pos_count, neg_count


def render_result_panel(
    label: str,
    confidence: float,
    scores: dict[str, float],
    raw_scores: dict[str, float],
    text: str,
    rating: Optional[int],
) -> None:
    styles = {
        "Positif": ("#D9F3E4", "#115E3C", LUCIDE_ICONS["check-circle"]),
        "Netral": ("#D6D8FF", "#3730A3", LUCIDE_ICONS["minus-circle"]),
        "Negatif": ("#FADAE2", "#6B1120", LUCIDE_ICONS["alert-circle"]),
    }
    pill_bg, pill_fg, icon_svg = styles.get(label, styles["Netral"])
    mode_txt = f"Teks + Rating {rating} Bintang" if rating is not None else "Murni Teks Komentar"

    bars_html = ""
    for cls_name in ("Positif", "Netral", "Negatif"):
        val = float(scores.get(cls_name, 0.0))
        w = min(max(val, 0.0), 100.0)
        bars_html += f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:4px;">
                <span style="font-weight:600;color:#4A101B;">{cls_name}</span>
                <span style="font-family:'JetBrains Mono',monospace;color:#6B1120;">{val:.2f}%</span>
            </div>
            <div style="width:100%;height:8px;background:#FCEEF2;border:1px solid #E5C7CE;border-radius:4px;overflow:hidden;">
                <div style="width:{w:.2f}%;height:100%;background:{COLOR_MAP[cls_name]};"></div>
            </div>
        </div>
        """

    render_html(
        f"""
        <div class="nectar-result-box">
            <div class="nectar-box-head">
                <span class="nectar-badge" style="background:{pill_bg};color:{pill_fg};">
                    {icon_svg}
                    <span>Sentimen {label}</span>
                </span>
                <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#6B1120;">
                    {html.escape(mode_txt)}
                </span>
            </div>
            <div class="nectar-box-body">
                <div style="display:flex;align-items:baseline;gap:10px;padding-bottom:12px;margin-bottom:12px;border-bottom:1px dashed #E5C7CE;">
                    <span class="conf-big">{confidence:.2f}%</span>
                    <span style="font-size:0.8rem;color:#7D4952;">tingkat keyakinan model</span>
                </div>
                <div style="font-size:0.7rem;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#8A4B56;margin-bottom:8px;">
                    Probabilitas Sentimen
                </div>
                {bars_html}
            </div>
        </div>
        """
    )

    highlighted_text, pos_cnt, neg_cnt = highlight_comment_html(text)
    render_html(
        f"""
        <div class="nectar-result-box" style="margin-bottom:0;">
            <div class="nectar-box-head">
                <span style="display:inline-flex;align-items:center;gap:6px;font-family:'Playfair Display',Georgia,serif;
                             font-size:1.05rem;font-weight:600;color:#6B1120;">
                    {LUCIDE_ICONS["scan-text"]}
                    <span>Kata Pemicu Ulasan</span>
                </span>
                <span style="font-size:0.72rem;color:#6B1120;font-weight:600;">
                    +{pos_cnt} / -{neg_cnt}
                </span>
            </div>
            <div class="nectar-box-body">
                <div style="background:#FFFBF7;border:1px solid #E5C7CE;border-radius:6px;padding:10px 12px;
                            font-size:0.88rem;line-height:1.65;color:#4A101B;">
                    {highlighted_text}
                </div>
            </div>
        </div>
        """
    )

    if rating is not None:
        if rating >= 4 and (raw_scores["Negatif"] > raw_scores["Positif"] or neg_cnt > pos_cnt):
            render_html(
                f"""
                <div style="display:flex;align-items:flex-start;gap:9px;margin-top:12px;padding:10px 12px;
                            border-radius:6px;background:#D6D8FF;border:1.5px solid #6B1120;color:#4A101B;
                            font-size:0.81rem;line-height:1.45;">
                    <span style="flex-shrink:0;padding-top:1px;color:#6B1120;">{LUCIDE_ICONS["alert-triangle"]}</span>
                    <div>
                        <strong>Catatan Kalibrasi:</strong> Rating tinggi ({rating}/5), tetapi teks cenderung berisi keluhan atau sarkasme.
                    </div>
                </div>
                """
            )
        elif rating <= 2 and (raw_scores["Positif"] > raw_scores["Negatif"] or pos_cnt > neg_cnt):
            render_html(
                f"""
                <div style="display:flex;align-items:flex-start;gap:9px;margin-top:12px;padding:10px 12px;
                            border-radius:6px;background:#D6D8FF;border:1.5px solid #6B1120;color:#4A101B;
                            font-size:0.81rem;line-height:1.45;">
                    <span style="flex-shrink:0;padding-top:1px;color:#6B1120;">{LUCIDE_ICONS["alert-triangle"]}</span>
                    <div>
                        <strong>Catatan Kalibrasi:</strong> Rating rendah ({rating}/5), tetapi isi komentar bernada positif.
                    </div>
                </div>
                """
            )


# ==============================================================================
# 6. SCALLOPED TOPBAR & EDITORIAL HERO
# ==============================================================================
render_html(
    """
    <div class="nectar-nav-wrap">
        <div class="nectar-nav">
            <div class="nav-links">
                <span>SENTIMEN ULASAN VIU</span>
            </div>
            <div class="nav-brand">sentinotes</div>
            <div class="nav-links nav-links-right">
                <span>POSITIF · NETRAL · NEGATIF</span>
            </div>
        </div>
        <div class="scallop-border"></div>
    </div>

    <div class="hero-area">
        <div>
            <div class="hero-kicker">(PYTORCH INDOBERT &amp; KALIBRASI BINTANG REVIEW)</div>
            <h1 class="hero-heading">Deteksi Sentimen<br>Ulasan Aplikasi Viu</h1>
            <p class="hero-sub">
                Klasifikasi otomatis ulasan pengguna Viu menjadi Positif, Netral, atau Negatif
                menggunakan PyTorch IndoBERT dengan kalibrasi bintang review.
            </p>
        </div>
        <div class="handwritten-note">
            bintang 5 belum tentu positif!
        </div>
    </div>
    """
)

# ==============================================================================
# 7. CHERRY CRIMSON SPIRAL-NOTEBOOK WORKSPACE
# ==============================================================================
with st.container(key="notebook_sheet"):
    with st.container(key="paper_inner"):
        render_html('<div class="punch-holes"></div>')

        tab1, tab2 = st.tabs(["Deteksi Ulasan Satuan", "Deteksi Massal & Dashboard (Excel / CSV)"])

        with tab1:
            col_in, col_out = st.columns([1.05, 1], gap="large")

            with col_in:
                section_heading(
                    "pen-line",
                    "Masukkan Ulasan Viu",
                    "Pilih contoh ulasan atau ketik manual di bawah.",
                )

                st.segmented_control(
                    "Contoh ulasan",
                    options=list(PRESET_SAMPLES.keys()),
                    key="preset_choice",
                    on_change=apply_preset_sample,
                    width="stretch",
                )

                user_text = st.text_area(
                    "Teks ulasan",
                    height=132,
                    placeholder="Contoh: Aplikasinya sering ngebug dan iklannya terlalu banyak...",
                    key="comment_text",
                )

                cur_text = st.session_state["comment_text"]
                word_cnt = len(cur_text.split()) if cur_text.strip() else 0
                st.caption(f"{word_cnt} kata · {len(cur_text)} karakter")

                use_star = st.checkbox("Sertakan Bintang Review (1–5 Bintang)", key="use_rating")
                star_rating: Optional[int] = None
                if use_star:
                    star_rating = st.segmented_control(
                        "Pilih rating bintang",
                        options=[1, 2, 3, 4, 5],
                        format_func=lambda x: f"{x} ★",
                        key="selected_rating",
                        required=True,
                    )

                st.button("Deteksi Sentimen Sekarang", type="primary", width="stretch")

            with col_out:
                if not user_text.strip():
                    st.info("Silakan masukkan teks komentar terlebih dahulu.")
                else:
                    label, conf, scores, raw_scores = predict_sentiment(user_text, star_rating)
                    render_result_panel(label, conf, scores, raw_scores, user_text, star_rating)

        with tab2:
            section_heading(
                "file-spreadsheet",
                "Upload File Excel / CSV untuk Deteksi Otomatis",
                "Unggah file ulasan untuk melabeli baris menjadi Positif, Netral, atau Negatif serta melihat dashboard otomatis.",
            )

            if pd is None:
                st.error("Package `pandas` belum terpasang. Jalankan `pip install -r requirements.txt`.")
            else:
                uploaded_file = st.file_uploader(
                    "Pilih file Excel (.xlsx) atau CSV (.csv)",
                    type=["xlsx", "csv"],
                )

                if uploaded_file is not None:
                    try:
                        if uploaded_file.name.endswith(".csv"):
                            df_up = pd.read_csv(uploaded_file)
                        elif uploaded_file.name.endswith(".xlsx"):
                            xls = pd.ExcelFile(uploaded_file)
                            sheet = st.selectbox("Pilih Sheet:", xls.sheet_names)
                            df_up = pd.read_excel(uploaded_file, sheet_name=sheet)
                        else:
                            st.error("Format file tidak didukung. Harap unggah file .csv atau .xlsx.")
                            st.stop()
                    except Exception as e:
                        st.error(f"Gagal membaca file: {e}")
                        st.stop()

                    if df_up.empty:
                        st.error("File yang diunggah kosong. Tidak ada data untuk diproses.")
                        st.stop()

                    cols = df_up.columns.tolist()
                    c1, c2 = st.columns(2)
                    with c1:
                        text_col = st.selectbox("Pilih Kolom Teks Komentar/Ulasan:", cols)
                    with c2:
                        star_col = st.selectbox("Pilih Kolom Rating Bintang (Opsional):", ["Tidak ada"] + cols)

                    max_limit = min(500, len(df_up))
                    if max_limit >= 10:
                        max_rows = st.slider(
                            "Jumlah baris yang diproses:",
                            min_value=10,
                            max_value=max_limit,
                            value=min(50, max_limit),
                        )
                    else:
                        max_rows = len(df_up)

                    if st.button("Proses Klasifikasi File", type="primary"):
                        subset = df_up.head(max_rows).copy()

                        # Validasi kolom teks kosong
                        valid_mask = subset[text_col].notna() & (subset[text_col].astype(str).str.strip() != "")
                        if valid_mask.sum() == 0:
                            st.error(f"Kolom **{text_col}** seluruhnya kosong atau tidak valid.")
                            st.stop()

                        dropped = len(subset) - int(valid_mask.sum())
                        if dropped > 0:
                            st.warning(f"{dropped} baris kosong pada kolom **{text_col}** dilewati otomatis.")

                        subset = subset[valid_mask].copy().reset_index(drop=True)

                        results_label = []
                        results_conf = []

                        progress = st.progress(0)
                        total_sub = max(len(subset), 1)
                        for idx, (_, row) in enumerate(subset.iterrows()):
                            txt = str(row[text_col])
                            star_val = None
                            if star_col != "Tidak ada" and pd.notna(row[star_col]):
                                try:
                                    star_val = float(row[star_col])
                                except Exception:
                                    star_val = None
                            lbl, cnf, _, _ = predict_sentiment(txt, star_val)
                            results_label.append(lbl)
                            results_conf.append(round(cnf, 2))
                            progress.progress((idx + 1) / total_sub)

                        progress.empty()
                        subset["Hasil_Sentimen"] = results_label
                        subset["Confidence_%"] = results_conf

                        # Simpan ke session_state agar tidak hilang saat Download CSV diklik
                        st.session_state["batch_df"] = subset
                        st.session_state["batch_text_col"] = text_col

                # --- TAMPILKAN HASIL, DOWNLOAD, & DASHBOARD OTOMATIS ---
                if "batch_df" in st.session_state:
                    res_df = st.session_state["batch_df"]
                    t_col = st.session_state["batch_text_col"]

                    total = len(res_df)
                    safe_total = max(total, 1)
                    pos_n = int((res_df["Hasil_Sentimen"] == "Positif").sum())
                    neu_n = int((res_df["Hasil_Sentimen"] == "Netral").sum())
                    neg_n = int((res_df["Hasil_Sentimen"] == "Negatif").sum())

                    render_html(
                        f"""
                        <div class="kpi-table">
                            <div class="kpi-cell dark">
                                <div class="kpi-cell-label">Diproses</div>
                                <div class="kpi-cell-val">{total}</div>
                                <div class="kpi-cell-sub">Baris ulasan</div>
                            </div>
                            <div class="kpi-cell">
                                <div class="kpi-cell-label">Positif</div>
                                <div class="kpi-cell-val" style="color:#115E3C;">{pos_n}</div>
                                <div class="kpi-cell-sub">{pos_n / safe_total * 100:.1f}%</div>
                            </div>
                            <div class="kpi-cell">
                                <div class="kpi-cell-label">Netral</div>
                                <div class="kpi-cell-val" style="color:#3730A3;">{neu_n}</div>
                                <div class="kpi-cell-sub">{neu_n / safe_total * 100:.1f}%</div>
                            </div>
                            <div class="kpi-cell">
                                <div class="kpi-cell-label">Negatif</div>
                                <div class="kpi-cell-val" style="color:#C8202B;">{neg_n}</div>
                                <div class="kpi-cell-sub">{neg_n / safe_total * 100:.1f}%</div>
                            </div>
                        </div>
                        """
                    )

                    st.dataframe(
                        res_df,
                        use_container_width=True,
                        height=300,
                    )

                    # Menggunakan sep=";" dan utf-8-sig agar otomatis rapi menjadi kolom di Excel Indonesia
                    csv_out = res_df.to_csv(index=False, sep=";").encode("utf-8-sig")
                    st.download_button(
                        "Download Hasil Klasifikasi (CSV)",
                        data=csv_out,
                        file_name="hasil_deteksi_sentimen.csv",
                        mime="text/csv",
                        type="primary",
                    )

                    # Dashboard Visualisasi Otomatis
                    st.markdown("---")
                    section_heading(
                        "bar-chart",
                        "Dashboard Visualisasi Otomatis",
                        "Proporsi sentimen dan kata yang paling sering muncul dari file yang diunggah.",
                    )

                    counts = res_df["Hasil_Sentimen"].value_counts().reset_index()
                    counts.columns = ["Sentimen", "Jumlah"]

                    if HAS_PLOTLY:
                        col_pie, col_bar = st.columns(2)
                        with col_pie:
                            fig_pie = px.pie(
                                counts,
                                names="Sentimen",
                                values="Jumlah",
                                color="Sentimen",
                                color_discrete_map=COLOR_MAP,
                                title="Proporsi Sentimen (%)",
                            )
                            fig_pie.update_traces(textinfo="percent+label")
                            fig_pie.update_layout(paper_bgcolor="#FFFDF9", font_color="#4A101B")
                            st.plotly_chart(fig_pie, use_container_width=True)

                        with col_bar:
                            fig_bar = px.bar(
                                counts,
                                x="Sentimen",
                                y="Jumlah",
                                color="Sentimen",
                                text="Jumlah",
                                color_discrete_map=COLOR_MAP,
                                title="Jumlah Ulasan per Sentimen",
                            )
                            fig_bar.update_traces(textposition="outside")
                            fig_bar.update_layout(
                                showlegend=False,
                                paper_bgcolor="#FFFDF9",
                                plot_bgcolor="#FFFDF9",
                                font_color="#4A101B",
                            )
                            st.plotly_chart(fig_bar, use_container_width=True)
                    else:
                        st.bar_chart(counts.set_index("Sentimen"))

                    # WordCloud Terpisah (Positif vs Negatif)
                    if HAS_WORDCLOUD:
                        col_wc1, col_wc2 = st.columns(2)
                        with col_wc1:
                            st.markdown("**WordCloud Ulasan Positif**")
                            wc_pos = generate_wordcloud(
                                res_df[res_df["Hasil_Sentimen"] == "Positif"][t_col],
                                colormap="Greens",
                            )
                            if wc_pos is not None:
                                fig_wcp, ax_wcp = plt.subplots(figsize=(6, 3.4))
                                ax_wcp.imshow(wc_pos, interpolation="bilinear")
                                ax_wcp.axis("off")
                                st.pyplot(fig_wcp)
                            else:
                                st.info("Tidak ada ulasan positif untuk ditampilkan.")

                        with col_wc2:
                            st.markdown("**WordCloud Ulasan Negatif**")
                            wc_neg = generate_wordcloud(
                                res_df[res_df["Hasil_Sentimen"] == "Negatif"][t_col],
                                colormap="Reds",
                            )
                            if wc_neg is not None:
                                fig_wcn, ax_wcn = plt.subplots(figsize=(6, 3.4))
                                ax_wcn.imshow(wc_neg, interpolation="bilinear")
                                ax_wcn.axis("off")
                                st.pyplot(fig_wcn)
                            else:
                                st.info("Tidak ada ulasan negatif untuk ditampilkan.")
                    else:
                        st.info("Install `wordcloud` dan `matplotlib` untuk menampilkan WordCloud.")

    render_html(
        """
        <div class="blush-footer-strip">
            <span>PSST! KALIBRASI RATING MEMBANTU MENDETEKSI SARKASME BINTANG 5</span>
        </div>
        """
    )