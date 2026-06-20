import re
import sys
import os
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
import altair as alt
import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.transcriptor import transcribir_video, transcribir_archivo
from src.extractor import extraer_afirmaciones
from src.checker import FactChecker
from src.llm_connectors.ollama_connector import OllamaConnector
from src.llm_connectors.openai_connector import OpenAIConnector
from src.llm_connectors.gemini_connector import GeminiConnector

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AletheIA - Auditoría Semántica",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── DESIGN SYSTEM ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;0,900;1,400&display=swap');

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
#MainMenu, footer { visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }

.main .block-container {
  padding: 2rem 2.5rem 3rem !important;
  max-width: 1440px !important;
}

/* ─── DARK SIDEBAR ─────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
  background: #0b1426 !important;
  border-right: 1px solid #1a2744 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span { color: #64748b !important; }
[data-testid="stSidebar"] strong { color: #cbd5e1 !important; }
[data-testid="stSidebar"] hr {
  border-color: #1e293b !important;
  opacity: 1 !important;
  margin: 12px 0 !important;
}

/* Sidebar radio — navigation list */
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display: none !important; }
[data-testid="stSidebar"] [data-baseweb="radio-group"] { gap: 2px !important; }
[data-testid="stSidebar"] [data-baseweb="radio"] {
  background: transparent !important;
  border-radius: 8px !important;
  padding: 10px 14px !important;
  margin: 0 !important;
  transition: background 0.14s !important;
  cursor: pointer !important;
}
[data-testid="stSidebar"] [data-baseweb="radio"]:hover { background: #152035 !important; }
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-child { display: none !important; }
[data-testid="stSidebar"] [data-baseweb="radio"] p {
  color: #94a3b8 !important;
  font-size: 0.875rem !important;
  font-weight: 500 !important;
  margin: 0 !important;
}
[data-testid="stSidebar"] [aria-checked="true"][data-baseweb="radio"] {
  background: rgba(37,99,235,0.15) !important;
  border-left: 3px solid #3b82f6 !important;
  padding-left: 11px !important;
}
[data-testid="stSidebar"] [aria-checked="true"][data-baseweb="radio"] p {
  color: #93c5fd !important;
  font-weight: 600 !important;
}

/* Sidebar selectbox */
[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
  background: #152035 !important;
  border-color: #1e3156 !important;
  color: #e2e8f0 !important;
  border-radius: 8px !important;
  font-size: 0.85rem !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill: #475569 !important; }

/* Sidebar metrics */
[data-testid="stSidebar"] [data-testid="stMetric"] {
  background: #0f1d33 !important;
  border: 1px solid #1e3156 !important;
  border-radius: 10px !important;
  padding: 10px 14px !important;
  margin-bottom: 6px !important;
}
[data-testid="stSidebar"] [data-testid="stMetric"] label {
  color: #334155 !important;
  font-size: 0.63rem !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
  color: #e2e8f0 !important;
  font-size: 1.3rem !important;
  font-weight: 700 !important;
}
[data-testid="stSidebar"] [data-testid="stCaption"] { color: #334155 !important; font-size: 0.72rem !important; }

/* Sidebar secondary button (cerrar sesión) */
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
  background: transparent !important;
  border: 1px solid #1e293b !important;
  color: #475569 !important;
  border-radius: 8px !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  transition: all 0.15s !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
  background: #152035 !important;
  border-color: #334155 !important;
  color: #94a3b8 !important;
}

/* ─── PRIMARY BUTTON ────────────────────────────────────────────────────────── */
[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%) !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 0.875rem !important;
  letter-spacing: 0.01em !important;
  box-shadow: 0 1px 4px rgba(29,78,216,0.25) !important;
  transition: all 0.18s ease !important;
}
[data-testid="stBaseButton-primary"]:hover {
  background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%) !important;
  box-shadow: 0 4px 16px rgba(37,99,235,0.45) !important;
  transform: translateY(-1px) !important;
}
[data-testid="stBaseButton-primary"]:disabled {
  background: #e2e8f0 !important;
  box-shadow: none !important;
  transform: none !important;
}

/* Download button */
[data-testid="stDownloadButton"] button {
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 0.83rem !important;
}

/* ─── TABS ──────────────────────────────────────────────────────────────────── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  background: #f1f5f9 !important;
  border-radius: 10px !important;
  padding: 4px !important;
  gap: 2px !important;
  border: 1px solid #e2e8f0 !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  border-radius: 7px !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: #64748b !important;
  background: transparent !important;
  border: none !important;
  padding: 8px 20px !important;
  transition: all 0.14s !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
  background: white !important;
  color: #0f172a !important;
  font-weight: 600 !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.08) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none !important; }

/* ─── INPUTS ────────────────────────────────────────────────────────────────── */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
  border-radius: 8px !important;
  border: 1.5px solid #e2e8f0 !important;
  background: #f8fafc !important;
  font-size: 0.875rem !important;
  color: #0f172a !important;
  transition: border-color 0.15s, box-shadow 0.15s, background 0.15s !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
  border-color: #3b82f6 !important;
  background: white !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important;
  outline: none !important;
}
[data-testid="stTextInput"] label,
[data-testid="stTextArea"] label,
[data-testid="stSelectbox"] label { font-size: 0.8rem !important; font-weight: 600 !important; color: #374151 !important; }

/* ─── CARDS / BORDERED CONTAINERS ──────────────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: white !important;
  border: 1px solid #e8edf5 !important;
  border-radius: 14px !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
  transition: box-shadow 0.2s, border-color 0.2s !important;
  padding: 20px !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow: 0 6px 20px rgba(0,0,0,0.07) !important;
  border-color: #cbd5e1 !important;
}

/* ─── PROGRESS BAR ──────────────────────────────────────────────────────────── */
[data-testid="stProgress"] [role="progressbar"] {
  height: 6px !important;
  background: #e2e8f0 !important;
  border-radius: 999px !important;
}
[data-testid="stProgress"] > div:first-child {
  font-size: 0.78rem !important;
  font-weight: 500 !important;
  color: #64748b !important;
  margin-bottom: 6px !important;
}
[data-testid="stProgress"] [role="progressbar"] > div {
  background: linear-gradient(90deg, #1d4ed8, #60a5fa) !important;
  border-radius: 999px !important;
}

/* ─── SEGMENTED CONTROL ─────────────────────────────────────────────────────── */
[data-testid="stSegmentedControl"] {
  background: #f1f5f9 !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 9px !important;
  padding: 3px !important;
}
[data-testid="stSegmentedControl"] button {
  border-radius: 6px !important;
  font-size: 0.76rem !important;
  font-weight: 500 !important;
  border: none !important;
  background: transparent !important;
  color: #64748b !important;
  padding: 5px 13px !important;
  transition: all 0.14s !important;
}
[data-testid="stSegmentedControl"] button[aria-checked="true"] {
  background: white !important;
  color: #0f172a !important;
  font-weight: 600 !important;
  box-shadow: 0 1px 4px rgba(0,0,0,0.1) !important;
}

/* ─── EXPANDER ──────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] details {
  border: 1px solid #e2e8f0 !important;
  border-radius: 9px !important;
  background: #f8fafc !important;
  overflow: hidden !important;
}
[data-testid="stExpander"] summary {
  font-size: 0.8rem !important;
  font-weight: 600 !important;
  color: #475569 !important;
  padding: 10px 14px !important;
  list-style: none !important;
}
[data-testid="stExpander"] summary:hover { background: #f1f5f9 !important; }

/* ─── STATUS WIDGET ─────────────────────────────────────────────────────────── */
[data-testid="stStatusWidget"] {
  border-radius: 10px !important;
  border: 1px solid #e2e8f0 !important;
  background: white !important;
}

/* ─── KPI METRICS (main area) ───────────────────────────────────────────────── */
[data-testid="stMetric"] label {
  font-size: 0.63rem !important;
  font-weight: 700 !important;
  color: #64748b !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
}
[data-testid="stMetricValue"] {
  font-size: 1.85rem !important;
  font-weight: 800 !important;
  color: #0f172a !important;
  letter-spacing: -0.03em !important;
}

/* ─── SCROLLBARS ────────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

/* ─── UTILITY CLASSES ───────────────────────────────────────────────────────── */
.ath-section-label {
  font-size: 0.62rem;
  font-weight: 700;
  color: #94a3b8;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  margin: 0 0 10px;
}
.ath-page-title {
  font-size: 1.65rem;
  font-weight: 800;
  color: #0f172a;
  letter-spacing: -0.04em;
  margin: 0 0 4px;
  line-height: 1.2;
}
.ath-page-subtitle {
  font-size: 0.875rem;
  color: #64748b;
  margin: 0 0 1.75rem;
}
.ath-kpi-card {
  background: white;
  border: 1px solid #e2e8f0;
  border-radius: 14px;
  padding: 1.4rem 1rem 1.3rem;
  text-align: center;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04);
  transition: box-shadow 0.2s, transform 0.2s;
}
.ath-kpi-card:hover { box-shadow: 0 8px 24px rgba(0,0,0,0.08); transform: translateY(-2px); }
.ath-kpi-value {
  font-size: 2.4rem;
  font-weight: 900;
  color: #1e3a8a;
  line-height: 1;
  letter-spacing: -0.05em;
}
.ath-kpi-label {
  font-size: 0.63rem;
  color: #64748b;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  font-weight: 600;
  margin-top: 9px;
}
.transcription-viewport {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 18px 20px;
  height: 380px;
  overflow-y: auto;
  font-size: 0.87rem;
  line-height: 1.7;
  color: #334155;
}
.ath-verdict-pill {
  display: inline-flex;
  align-items: center;
  padding: 3px 11px;
  border-radius: 5px;
  font-size: 0.65rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: white;
}
.ath-bar-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 9px;
}
.ath-bar-label {
  min-width: 108px;
  font-size: 0.72rem;
  color: #64748b;
  text-align: right;
  white-space: nowrap;
  font-weight: 500;
}
.ath-bar-track {
  flex: 1;
  background: #f1f5f9;
  border-radius: 6px;
  height: 18px;
  overflow: hidden;
}
.ath-bar-fill { height: 100%; border-radius: 6px; }
.ath-bar-count {
  font-size: 0.82rem;
  font-weight: 700;
  min-width: 22px;
  text-align: right;
}
</style>
""", unsafe_allow_html=True)

# ── ALTAIR THEME ───────────────────────────────────────────────────────────────
alt.themes.register("aletheia", lambda: {
    "config": {
        "background": "white",
        "view": {"stroke": "transparent", "padding": {"top": 8, "bottom": 8}},
        "axis": {
            "labelColor": "#64748b", "titleColor": "#475569",
            "gridColor": "#f1f5f9", "domainColor": "#e2e8f0",
            "tickColor": "#e2e8f0", "labelFontSize": 11,
        },
        "legend": {
            "labelColor": "#475569", "titleColor": "#64748b",
            "labelFontSize": 11, "titleFontSize": 11,
        },
        "title": {"color": "#0f172a", "fontSize": 13, "fontWeight": 600},
    }
})
alt.themes.enable("aletheia")


# ── PLATFORM DETECTION ─────────────────────────────────────────────────────────
def _detectar_plataforma(url: str) -> str:
    u = url.lower()
    if "youtube.com" in u or "youtu.be" in u:
        return "youtube"
    if "instagram.com" in u:
        return "instagram"
    if "tiktok.com" in u:
        return "tiktok"
    if "twitter.com" in u or "x.com" in u:
        return "twitter"
    if "facebook.com" in u or "fb.watch" in u:
        return "facebook"
    return "generic"


# ── VERDICT HELPERS ────────────────────────────────────────────────────────────
_VERDICTS = {
    "falso":      ("FALSO",         "#dc2626", (220,  38,  38)),
    "false":      ("FALSO",         "#dc2626", (220,  38,  38)),
    "incorrecto": ("FALSO",         "#dc2626", (220,  38,  38)),
    "cierto":     ("VERIFICADO",    "#16a34a", ( 22, 163,  74)),
    "verdadero":  ("VERIFICADO",    "#16a34a", ( 22, 163,  74)),
    "correcto":   ("VERIFICADO",    "#16a34a", ( 22, 163,  74)),
    "engañoso":   ("ENGAÑOSO",      "#d97706", (217, 119,   6)),
    "mislead":    ("ENGAÑOSO",      "#d97706", (217, 119,   6)),
    "parcial":    ("ENGAÑOSO",      "#d97706", (217, 119,   6)),
    "exager":     ("ENGAÑOSO",      "#d97706", (217, 119,   6)),
}
_DEFAULT = ("INDETERMINADO", "#64748b", (100, 116, 139))


def clasificar(texto: str):
    lower = texto.lower()
    for kw, v in _VERDICTS.items():
        if kw in lower:
            return v
    return _DEFAULT


def strip_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*",     r"\1", text)
    text = re.sub(r"#{1,6}\s",      "",    text)
    return text.strip()


def pdf_safe(s: str) -> str:
    for orig, repl in [
        ("🛡️", "[Veredicto]"), ("📝", "[Texto]"), ("🔍", "[Analisis]"),
        ("✨", "*"), ("📂", "[Archivo]"), ("🔴", "[FALSO]"),
        ("🟢", "[VERIFICADO]"), ("🟡", "[ENGAÑOSO]"), ("⚪", "[INDETERMINADO]"),
        ("—", "-"), ("–", "-"), ("‘", "'"), ("’", "'"),
        ("“", '"'), ("”", '"'), ("…", "..."), ("·", "*"),
        ("→", "->"), ("←", "<-"), ("•", "-"), ("»", '"'), ("«", '"'),
        ("−", "-"), ("×", "x"), (" ", " "), ("​", ""),
    ]:
        s = s.replace(orig, repl)
    return s.encode("latin-1", errors="ignore").decode("latin-1")


def calcular_coste(model_name: str, input_tokens: int, output_tokens: int) -> float:
    if not input_tokens or not output_tokens:
        return 0.0
    n = model_name.lower()
    if any(kw in n for kw in ("mistral", "groq", "gemini", "llama")):
        return 0.0
    if "gpt-4o-mini" in n:
        return (input_tokens * 0.150 + output_tokens * 0.600) / 1_000_000
    elif "haiku" in n:
        return (input_tokens * 0.250 + output_tokens * 1.250) / 1_000_000
    elif "sonar" in n or "perplexity" in n:
        return (input_tokens * 1.000 + output_tokens * 1.000) / 1_000_000
    return 0.0


_AUTH_DOMS = {
    "pubmed", "ncbi.nlm.nih.gov", "who.int", "nih.gov", "cdc.gov",
    "nature.com", "science.org", "bmj.com", "thelancet.com", "nejm.org",
    "ecb.europa.eu", "bde.es", "federalreserve.gov", "oecd.org",
    "imf.org", "worldbank.org", "boe.es", "bundesbank.de", "europa.eu",
}

def _source_chip(f: dict) -> str:
    _u  = f.get("url", "").lower()
    _n  = f.get("fuente", "Fuente")[:44]
    _auth = any(d in _u for d in _AUTH_DOMS)
    _bg, _color, _border, _tag_color, _tag = (
        ("#0f2d52", "#bfdbfe", "#1d4ed8", "#60a5fa", "AUTORIDAD")
        if _auth else
        ("#1e293b", "#cbd5e1", "#334155", "#64748b", "WEB")
    )
    return (
        f"<a href='{f.get('url','#')}' target='_blank' "
        f"style='display:inline-flex;align-items:center;gap:5px;background:{_bg};"
        f"color:{_color};border-radius:5px;padding:3px 9px;font-size:0.69rem;"
        f"text-decoration:none;margin:2px 2px;border:1px solid {_border};'>"
        f"<span style='font-size:0.57rem;font-weight:800;text-transform:uppercase;"
        f"letter-spacing:0.06em;color:{_tag_color};'>{_tag}</span>{_n}</a>"
    )


# ── PDF GENERATOR ──────────────────────────────────────────────────────────────
class _PDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 7, "AletheIA - Informe Analítico de Verificación",
                  new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(226, 232, 240)
        self.set_line_width(0.3)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 8, f"Página {self.page_no()}", align="C")


def generar_pdf(texto: str, resultados: list, analyst: str = "") -> bytes:
    pdf = _PDF()
    pdf.set_auto_page_break(auto=True, margin=22)
    pdf.set_margins(20, 20, 20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 12, "AletheIA", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 7, "Informe de verificacion de afirmaciones (RAG Pipeline)",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)
    pdf.set_draw_color(226, 232, 240)
    pdf.set_line_width(0.5)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(6)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 116, 139)
    fecha = datetime.now().strftime("%d/%m/%Y  %H:%M")
    pdf.cell(0, 5.5, f"Fecha del analisis:         {fecha}",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if analyst:
        pdf.cell(0, 5.5, f"Analista:                   {pdf_safe(analyst)}",
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(0, 5.5, f"Afirmaciones analizadas:   {len(resultados)}",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    counts = {"cierto": 0, "falso": 0, "enganoso": 0, "ind": 0}
    for r in resultados:
        lbl, _, _ = clasificar(r["veredicto"])
        if lbl == "VERIFICADO":  counts["cierto"]   += 1
        elif lbl == "FALSO":     counts["falso"]    += 1
        elif lbl == "ENGAÑOSO":  counts["enganoso"] += 1
        else:                    counts["ind"]       += 1
    pdf.cell(0, 5.5,
             f"Verificadas: {counts['cierto']}   Falsas: {counts['falso']}   "
             f"Enganosas: {counts['enganoso']}   Sin determinar: {counts['ind']}",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(10)

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "Resumen de afirmaciones", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    W = [10, 122, 48]
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.set_text_color(71, 85, 105)
    pdf.set_font("Helvetica", "B", 8)
    pdf.cell(W[0], 7, "#",          border=1, align="C", fill=True, new_x=XPos.RIGHT,   new_y=YPos.TOP)
    pdf.cell(W[1], 7, "Afirmacion", border=1,            fill=True, new_x=XPos.RIGHT,   new_y=YPos.TOP)
    pdf.cell(W[2], 7, "Veredicto",  border=1, align="C", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 8)
    for i, r in enumerate(resultados, 1):
        label, _, rgb = clasificar(r["veredicto"])
        claim_t = pdf_safe((r["claim"][:88] + "...") if len(r["claim"]) > 88 else r["claim"])
        pdf.set_text_color(30, 41, 59)
        pdf.cell(W[0], 6, str(i),  border=1, align="C", new_x=XPos.RIGHT,   new_y=YPos.TOP)
        pdf.cell(W[1], 6, claim_t, border=1,            new_x=XPos.RIGHT,   new_y=YPos.TOP)
        pdf.set_text_color(*rgb)
        pdf.cell(W[2], 6, label,   border=1, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "Analisis detallado", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(226, 232, 240)
    pdf.set_line_width(0.4)
    pdf.line(20, pdf.get_y(), 190, pdf.get_y())
    pdf.ln(6)

    for i, r in enumerate(resultados, 1):
        label, _, rgb = clasificar(r["veredicto"])
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 5, pdf_safe(f"Afirmacion {i}  ·  {r['category']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(30, 41, 59)
        pdf.multi_cell(0, 5.5, pdf_safe(f'"{r["claim"]}"'))
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*rgb)
        pdf.cell(0, 6, f"Veredicto: {label}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(51, 65, 85)
        clean = strip_md(r["veredicto"])
        body  = "\n".join(l for l in clean.split("\n") if not l.lower().lstrip().startswith("veredicto:")).strip()
        pdf.multi_cell(0, 5, pdf_safe(body))
        pdf.ln(2)
        if r.get("fuentes"):
            pdf.set_font("Helvetica", "B", 7.5)
            pdf.set_text_color(148, 163, 184)
            pdf.cell(0, 5, "FUENTES CONSULTADAS", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", "", 7.5)
            pdf.set_text_color(37, 99, 235)
            for f in r["fuentes"][:5]:
                pdf.multi_cell(0, 4.5, pdf_safe(f"  • {f['fuente']}"), link=f.get("url", ""), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(6)
        pdf.set_draw_color(226, 232, 240)
        pdf.set_line_width(0.3)
        pdf.line(20, pdf.get_y(), 190, pdf.get_y())
        pdf.ln(6)

    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(148, 163, 184)
    pdf.multi_cell(0, 4.5,
        "Este informe es una herramienta de apoyo al analisis y no sustituye la "
        "verificacion manual por parte de un profesional. Los veredictos deben "
        "interpretarse junto con las fuentes citadas.")
    return bytes(pdf.output())


# ── JSON DATABASE ──────────────────────────────────────────────────────────────
_DB_PATH = Path(__file__).parent.parent / "data" / "aletheia_db.json"


def cargar_db() -> dict:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not _DB_PATH.exists():
        _DB_PATH.write_text("{}", encoding="utf-8")
        return {}
    try:
        return json.loads(_DB_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def guardar_db(db: dict) -> None:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    _DB_PATH.write_text(json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8")


# ── SESSION STATE ──────────────────────────────────────────────────────────────
_SS_DEFAULTS: dict = {
    "usuario_activo":      None,
    "nav_pagina":          "Nueva Revisión",
    "resultados":          None,
    "texto":               None,
    "claims":              None,
    "metricas_respuestas": None,
    "model_name":          None,
    "input_type":          None,
    "input_source_ref":    None,
}
for _k, _v in _SS_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════════════════════════════════════
# LOGIN — split-screen: brand panel left, form right
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.usuario_activo is None:
    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)
    _, col_brand, col_form, _ = st.columns([0.35, 1.05, 1, 0.35])

    with col_brand:
        st.markdown("""
        <div style="background:linear-gradient(160deg,#0c1524 0%,#1a337a 100%);
                    border-radius:20px;padding:3rem 2.5rem;min-height:540px;
                    display:flex;flex-direction:column;justify-content:center;">
          <div style="font-size:2.6rem;margin-bottom:0.6rem;line-height:1;">⚖️</div>
          <h1 style="font-size:2.5rem;font-weight:900;color:white;
                     letter-spacing:-0.05em;margin:0 0 0.4rem;line-height:1.1;">AletheIA</h1>
          <p style="color:#93c5fd;font-size:0.92rem;margin:0 0 2.5rem;
                    line-height:1.55;font-weight:400;">
            Plataforma de Auditoría Semántica<br>y Verificación de Hechos con IA
          </p>

          <div style="display:flex;align-items:flex-start;gap:13px;margin-bottom:20px;">
            <div style="background:rgba(255,255,255,0.08);border-radius:9px;
                        min-width:36px;height:36px;display:flex;align-items:center;
                        justify-content:center;font-size:0.9rem;">🎙️</div>
            <div>
              <p style="color:#e2e8f0;font-size:0.83rem;font-weight:600;margin:2px 0 3px;">Transcripción Multimedia</p>
              <p style="color:#475569;font-size:0.75rem;margin:0;line-height:1.45;">YouTube, Instagram, TikTok y archivos locales vía Whisper</p>
            </div>
          </div>

          <div style="display:flex;align-items:flex-start;gap:13px;margin-bottom:20px;">
            <div style="background:rgba(255,255,255,0.08);border-radius:9px;
                        min-width:36px;height:36px;display:flex;align-items:center;
                        justify-content:center;font-size:0.9rem;">🔬</div>
            <div>
              <p style="color:#e2e8f0;font-size:0.83rem;font-weight:600;margin:2px 0 3px;">Verificación RAG Multi-Fuente</p>
              <p style="color:#475569;font-size:0.75rem;margin:0;line-height:1.45;">Google Fact Check, PubMed, MEDLINE</p>
            </div>
          </div>

          <div style="display:flex;align-items:flex-start;gap:13px;">
            <div style="background:rgba(255,255,255,0.08);border-radius:9px;
                        min-width:36px;height:36px;display:flex;align-items:center;
                        justify-content:center;font-size:0.9rem;">🧠</div>
            <div>
              <p style="color:#e2e8f0;font-size:0.83rem;font-weight:600;margin:2px 0 3px;">Motor Multi-LLM</p>
              <p style="color:#475569;font-size:0.75rem;margin:0;line-height:1.45;">GPT-4o · Llama / Mistral · Gemini</p>
            </div>
          </div>

          <div style="margin-top:2.5rem;padding-top:1.5rem;
                      border-top:1px solid rgba(255,255,255,0.07);">
            <p style="color:#1e3a5f;font-size:0.68rem;margin:0;
                      text-transform:uppercase;letter-spacing:0.1em;font-weight:600;">
              TFM · MUIAA · 2026
            </p>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_form:
        st.markdown("""
        <div style="padding:0.5rem 0 1.5rem;text-align: center;">
          <h2 style="font-size:1.6rem;font-weight:800;color:#0f172a;
                     letter-spacing:-0.04em;margin:0 0 0.3rem;">Acceso al Workspace</h2>
          <p style="color:#94a3b8;font-size:0.83rem;margin:0 0 1.8rem;">
            Introduce tus credenciales de analista para continuar.
          </p>
        </div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            _login_usr = st.text_input("Usuario", placeholder="Identificador de analista", key="login_usr_box")
            _login_pwd = st.text_input("Contraseña", type="password", placeholder="••••••••", key="login_pwd_box")
            st.markdown(
                "<p style='font-size:0.73rem;color:#94a3b8;margin:-2px 0 14px;'>"
                "Primera vez: el sistema creará tu cuenta automáticamente.</p>",
                unsafe_allow_html=True,
            )
            _btn_login = st.button("Acceder al Workspace →", type="primary", width='stretch', key="login_submit_btn")

            if _btn_login:
                if not _login_usr.strip() or not _login_pwd.strip():
                    st.error("Introduce usuario y contraseña.")
                else:
                    _db  = cargar_db()
                    _usr = _login_usr.strip()
                    if _usr not in _db:
                        _db[_usr] = {"password": _login_pwd, "history": []}
                        guardar_db(_db)
                        st.session_state.usuario_activo = _usr
                        st.rerun()
                    elif _db[_usr].get("password") == _login_pwd:
                        st.session_state.usuario_activo = _usr
                        st.rerun()
                    else:
                        st.error("Contraseña incorrecta para el usuario indicado.")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# WORKSPACE — authenticated
# ══════════════════════════════════════════════════════════════════════════════
usuario = st.session_state.usuario_activo

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
# ── FUNCIÓN DE RETORNO (CALLBACK) PARA SINCRONIZACIÓN INMEDIATA ──────────────
def actualizar_navegacion():
    # Sincroniza inmediatamente el estado de la página antes del re-renderizado
    st.session_state.nav_pagina = st.session_state.radio_nav

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="padding:1.4rem 1rem 1rem;border-bottom:1px solid #1a2744;margin-bottom:4px;">
      <div style="display:flex;align-items:center;gap:9px;margin-bottom:12px;">
        <span style="font-size:1.5rem;line-height:1;">⚖️</span>
        <span style="font-size:1.15rem;font-weight:800;color:#e2e8f0;letter-spacing:-0.03em;">AletheIA</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;background:#111f38;border-radius:8px;padding:8px 10px;">
        <div style="width:28px;height:28px;background:linear-gradient(135deg,#1d4ed8,#3b82f6);border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:0.75rem;font-weight:700;color:white;flex-shrink:0;">
          {usuario[0].upper()}
        </div>
        <div>
          <p style="font-size:0.75rem;font-weight:600;color:#cbd5e1;margin:0;line-height:1.2;">{usuario}</p>
          <p style="font-size:0.67rem;color:#334155;margin:0;">Analista activo</p>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<p style='font-size:0.62rem;font-weight:700;color:#1e3a5f;text-transform:uppercase;letter-spacing:1em;margin:12px 14px 4px;'>Navegación</p>", unsafe_allow_html=True)

    # SOLUCIÓN: Usar 'key' y 'on_change' para forzar la actualización en un solo clic
    pagina = st.radio(
        "nav",
        options=["Nueva Revisión", "Historial de Auditorías"],
        index=["Nueva Revisión", "Historial de Auditorías"].index(
            st.session_state.get("nav_pagina", "Nueva Revisión")
        ),
        key="radio_nav",
        on_change=actualizar_navegacion
    )
    st.session_state.nav_pagina = pagina

    if pagina == "Nueva Revisión":
        st.markdown("<div style='margin-top:4px'></div>", unsafe_allow_html=True)
        st.divider()
        st.markdown("<p style='font-size:0.62rem;font-weight:700;color:#1e3a5f;text-transform:uppercase;letter-spacing:0.1em;margin:0 14px 8px;'>Motor Cognitivo LLM</p>", unsafe_allow_html=True)
        modelo_seleccionado = st.selectbox(
            "Modelo",
            options=["Llama 3 (Local)", "Mistral (Local)", "Llama 3.3 70B (Groq)", "Gemini 2.5 Flash (Google)"],
            index=0,
            label_visibility="collapsed",
        )

        if st.session_state.get("metricas_respuestas"):
            st.divider()
            st.markdown("<p style='font-size:0.62rem;font-weight:700;color:#1e3a5f;text-transform:uppercase;letter-spacing:0.1em;margin:0 14px 8px;'>Métricas de Operación</p>", unsafe_allow_html=True)
            _mets = st.session_state.metricas_respuestas
            _lat  = sum(r["latency_ms"] for r in _mets) / 1000.0
            _tin  = sum(r["input_tokens"]  or 0 for r in _mets)
            _tout = sum(r["output_tokens"] or 0 for r in _mets)
            _cost = sum(calcular_coste(r["model_name"], r["input_tokens"], r["output_tokens"]) for r in _mets)
            st.metric("Modelo", st.session_state.get("model_name", ""))
            _ms1, _ms2 = st.columns(2)
            with _ms1: st.metric("Latencia", f"{_lat:.1f}s")
            with _ms2: st.metric("Coste",    f"${_cost:.4f}" if _cost else "Gratis")
            _tok = f"{_tin:,} / {_tout:,}" if (_tin or _tout) else "N/D (local)"
            st.caption(f"Tokens E/S: {_tok}")
        else:
            st.divider()
            st.markdown("""
            <div style="padding:12px 14px;background:#0f1d33;border-radius:9px;
                        border:1px solid #1e3156;margin:0 4px;">
              <p style="font-size:0.67rem;font-weight:700;color:#1e3a5f;
                        text-transform:uppercase;letter-spacing:0.08em;margin:0 0 8px;">
                Bases Conectadas
              </p>
              <p style="font-size:0.75rem;color:#334155;margin:0;line-height:1.7;">
                · Google Fact Check Engine<br>
                · PubMed / MEDLINE Index<br>
                · Búsqueda Web Estructurada
              </p>
            </div>
            """, unsafe_allow_html=True)
    else:
        modelo_seleccionado = "Llama 3 (Local)"

    st.divider()
    if st.button("Cerrar Sesión", width='stretch', type="secondary"):
        for _k, _v in _SS_DEFAULTS.items():
            st.session_state[_k] = _v
        st.rerun()


# ── LLM CONNECTOR FACTORY ──────────────────────────────────────────────────────
def obtener_conector(nombre_modelo):
    if nombre_modelo == "Llama 3 (Local)":
        return OllamaConnector(model_name="llama3", temperature=0.0)
    elif nombre_modelo == "Mistral (Local)":
        return OllamaConnector(model_name="mistral", temperature=0.0)
    elif nombre_modelo == "Llama 3.3 70B (Groq)":
        import config as _cfg
        groq_key = _cfg.GROQ_API_KEY
        if not groq_key:
            try:
                groq_key = st.secrets.get("GROQ_API_KEY", "")
            except Exception:
                pass
        return OpenAIConnector(
            model_name="llama-3.3-70b-versatile",
            temperature=0.0,
            base_url="https://api.groq.com/openai/v1",
            api_key=groq_key,
        )
    elif nombre_modelo == "Gemini 2.5 Flash (Google)":
        return GeminiConnector(model_name="gemini-2.5-flash", temperature=0.0)
    return OllamaConnector(model_name="llama3", temperature=0.0)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: NUEVA REVISIÓN
# ══════════════════════════════════════════════════════════════════════════════
if pagina == "Nueva Revisión":
    st.markdown("""
    <p class="ath-page-title">Espacio de Trabajo</p>
    <p class="ath-page-subtitle">Verificación automatizada de flujos multimedia con RAG multi-fuente.</p>
    """, unsafe_allow_html=True)
    st.divider()

    input_source    = None
    input_type      = None
    manual_category = "Salud"
    manual_why      = ""

    tab_url, tab_file, tab_manual = st.tabs(["URL de vídeo / red social", "Archivo de vídeo / audio", "Afirmación manual"])

    with tab_url:
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        url_raw = st.text_input("URL de vídeo", placeholder="https://www.youtube.com/watch?v=…  ·  https://www.instagram.com/reel/…  ·  https://www.tiktok.com/@…", label_visibility="collapsed")
        if url_raw.strip():
            input_source = url_raw.strip()
            input_type   = "url"

    with tab_file:
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        uploaded = st.file_uploader("Formatos admitidos: mp4, mp3, m4a, wav, webm", type=["mp4", "mp3", "m4a", "wav", "webm"], label_visibility="collapsed")
        if uploaded:
            input_source = uploaded
            input_type   = "file"

    with tab_manual:
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        claim_escrito = st.text_area("Afirmación", placeholder="Ingresa la afirmación fáctica que deseas contrastar con fuentes…", height=90, label_visibility="collapsed")
        _cc, _cw = st.columns([1, 2])
        with _cc:
            manual_category = st.selectbox("Categoría", options=["Salud", "Nutrición", "Medicina", "Ciencia", "Economía", "Política", "Tecnología", "Historia", "Medio ambiente", "Otro"])
        with _cw:
            manual_why = st.text_input("Aspecto a verificar (opcional)", placeholder="Ej: Reducción del PIB en el último trimestre")
        if claim_escrito.strip():
            input_source = claim_escrito.strip()
            input_type   = "manual"

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    _btn_label = "Verificar afirmación" if input_type == "manual" else "Iniciar Análisis de Contenido"
    run_btn = st.button(_btn_label, type="primary", disabled=(input_source is None), width='stretch')

    if run_btn and input_source:
        for _k in ("resultados", "texto", "claims", "metricas_respuestas", "model_name", "input_type", "input_source_ref"):
            st.session_state[_k] = None

        connector = obtener_conector(modelo_seleccionado)

        if input_type == "manual":
            texto  = input_source
            #why_v  = manual_why.strip() or "Verificar la veracidad de la afirmación."
            #claims = [{"text": input_source, "category": manual_category, "why_verifiable": why_v}]
        else:
            _transcripcion_error = None
            with st.status("Transcribiendo el audio mediante Whisper…", expanded=True) as _s1:
                try:
                    texto = (
                        transcribir_video(input_source, connector=connector)
                        if input_type == "url"
                        else transcribir_archivo(input_source, connector=connector)
                    )
                    if texto:
                        _n_palabras = len(texto.split())
                        _s1.update(label=f"Transcripción completada · {_n_palabras:,} palabras", state="complete", expanded=False)
                    else:
                        _transcripcion_error = "La transcripción no devolvió texto utilizable."
                        _s1.update(label="Error en la transcripción", state="error", expanded=False)
                except Exception as e:
                    _transcripcion_error = str(e)
                    _s1.update(label="Error crítico en el transcriptor", state="error", expanded=False)

            if _transcripcion_error:
                st.error(f"Transcripción fallida: {_transcripcion_error}")
                st.stop()

        _extraccion_error = None
        with st.status("Aislando afirmaciones verificables…", expanded=True) as _s2:
            try:
                claims = extraer_afirmaciones(texto, connector=connector)
                if claims:
                    _s2.update(label=f"{len(claims)} afirmaciones detectadas", state="complete", expanded=False)
                else:
                    _extraccion_error = "no_claims"
                    _s2.update(label="Sin afirmaciones verificables detectadas", state="error", expanded=False)
            except Exception as e:
                _extraccion_error = str(e)
                _s2.update(label="Error en el extractor semántico", state="error", expanded=False)

            if _extraccion_error == "no_claims":
                st.warning("No se han aislado afirmaciones verificables en el contenido.")
                st.stop()
            elif _extraccion_error:
                st.error(f"Fallo en el extractor semántico: {_extraccion_error}")
                st.stop()

        # Inicializamos st.session_state.resultados a PENDIENTE para forzar el redibujado reactivo del dual-panel
        st.session_state.resultados       = [{"claim": c["text"], "category": c["category"], "veredicto": "PENDIENTE", "fuentes": []} for c in claims]
        st.session_state.texto            = texto
        st.session_state.claims           = claims
        st.session_state.model_name       = modelo_seleccionado
        st.session_state.input_type       = input_type
        st.session_state.input_source_ref = input_source
        st.session_state.metricas_respuestas = None

        st.rerun()

    # ── RESULTS: DUAL-PANEL ────────────────────────────────────────────────────
    if st.session_state.resultados:
        texto      = st.session_state.texto
        resultados = st.session_state.resultados

        n_tot = len(resultados)
        n_v   = sum(1 for r in resultados if clasificar(r["veredicto"])[0] == "VERIFICADO")
        n_f   = sum(1 for r in resultados if clasificar(r["veredicto"])[0] == "FALSO")
        n_e   = sum(1 for r in resultados if clasificar(r["veredicto"])[0] == "ENGAÑOSO")
        n_i   = n_tot - n_v - n_f - n_e

        st.divider()
        col_izq, col_der = st.columns([1, 1.25], gap="large")

        # LEFT PANEL — source media + transcript
        with col_izq:
            _it  = st.session_state.get("input_type")
            _src = st.session_state.get("input_source_ref")

            if _src and _it == "url":
                import streamlit.components.v1 as _cmp
                _plataforma = _detectar_plataforma(str(_src))
                if _plataforma == "youtube":
                    _m = re.search(r"(?:v=|youtu\.be/|shorts/)([^&\n?#]+)", str(_src))
                    if _m:
                        _cmp.html(
                            f'<iframe width="100%" height="250" '
                            f'src="https://www.youtube.com/embed/{_m.group(1)}" '
                            f'frameborder="0" allow="accelerometer; autoplay; clipboard-write; '
                            f'encrypted-media; gyroscope; picture-in-picture" allowfullscreen>'
                            f'</iframe>',
                            height=260,
                        )
                else:
                    _PLATFORM_META = {
                        "instagram": ("📸", "Instagram",    "#E1306C", "#3d0d1a"),
                        "tiktok":    ("🎵", "TikTok",       "#69C9D0", "#0d1a1b"),
                        "twitter":   ("🐦", "Twitter / X",  "#1DA1F2", "#0d1e2e"),
                        "facebook":  ("📘", "Facebook",     "#1877F2", "#0d1a2e"),
                        "generic":   ("🎬", "Vídeo externo","#94a3b8", "#1a1f2e"),
                    }
                    _icon, _pname, _pcolor, _pbg = _PLATFORM_META.get(_plataforma, _PLATFORM_META["generic"])
                    _url_short = str(_src)[:72] + ("…" if len(str(_src)) > 72 else "")
                    _cmp.html(
                        f'<div style="background:{_pbg};border:1px solid {_pcolor}55;border-radius:12px;'
                        f'padding:20px 22px;display:flex;flex-direction:column;gap:10px;font-family:Inter,sans-serif;">'
                        f'<div style="display:flex;align-items:center;gap:10px;">'
                        f'<span style="font-size:1.6rem;line-height:1;">{_icon}</span>'
                        f'<span style="font-size:1rem;font-weight:700;color:{_pcolor};">{_pname}</span>'
                        f'</div>'
                        f'<p style="font-size:0.74rem;color:#94a3b8;margin:0;word-break:break-all;line-height:1.4;">{_url_short}</p>'
                        f'<a href="{str(_src)}" target="_blank" '
                        f'style="display:inline-block;background:{_pcolor};color:#fff;border-radius:7px;'
                        f'padding:8px 18px;font-size:0.8rem;font-weight:600;text-decoration:none;'
                        f'text-align:center;letter-spacing:0.01em;">Ver en plataforma →</a>'
                        f'</div>',
                        height=180,
                    )
            elif _src and _it == "file":
                try:
                    _ext = getattr(_src, "name", "").rsplit(".", 1)[-1].lower()
                    (st.audio if _ext in ("mp3", "m4a", "wav") else st.video)(_src)
                except Exception:
                    pass

            _panel_title = "Afirmación Analizada" if _it == "manual" else "Flujo Textual Recuperado"
            st.markdown(f"<p class='ath-section-label' style='margin-top:16px;'>{_panel_title}</p>", unsafe_allow_html=True)

            if _it == "manual":
                st.info(texto)
            elif texto:
                st.markdown(f"<div class='transcription-viewport'>{texto}</div>", unsafe_allow_html=True)

        # RIGHT PANEL — verdict cards
        with col_der:
            hay_pendientes = any(r.get("veredicto") == "PENDIENTE" for r in resultados)

            if hay_pendientes:
                # Botón de exportar PDF deshabilitado inicialmente
                pdf_btn_ph = st.empty()
                pdf_btn_ph.button("Exportar Informe Técnico (PDF)", disabled=True, type="primary", key="pdf_btn_dis", width='stretch')

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                st.markdown("<p class='ath-section-label'>Diagnóstico de Fiabilidad</p>", unsafe_allow_html=True)

                # Placeholder para el gráfico dinámico de Diagnóstico de Fiabilidad
                diag_ph = st.empty()
                
                st.markdown("<p class='ath-section-label' style='margin-top:14px;'>Afirmaciones Detectadas</p>", unsafe_allow_html=True)
                
                placeholders_cards = []
                for i, r in enumerate(resultados):
                    ph = st.empty()
                    placeholders_cards.append(ph)
                    with ph.container(border=True):
                        st.markdown(
                            f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:2px;'>"
                            f"<span class='ath-verdict-pill' style='background:#64748b;'>PENDIENTE</span>"
                            f"<span style='color:#94a3b8;font-size:0.75rem;'>{r['category']}</span>"
                            f"<span style='margin-left:auto;font-size:0.67rem;color:#94a3b8;"
                            f"background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;"
                            f"padding:1px 7px;font-weight:500;'>#{i+1}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<p style='font-size:0.85rem;font-style:italic;color:#1e293b;"
                            f"margin:8px 0 6px;border-left:3px solid #64748b;padding-left:10px;"
                            f"line-height:1.55;border-radius:0 4px 4px 0;'>\"{r['claim']}\"</p>",
                            unsafe_allow_html=True,
                        )
                        st.markdown("⏳ *Buscando evidencias y analizando con el LLM...*")

                # Proceso de ejecución paralela asíncrona in-situ
                import asyncio
                
                connector = obtener_conector(st.session_state.model_name)
                checker = FactChecker(connector=connector)
                resultados_finales = list(resultados)

                async def procesar_todo_async():
                    def update_diagnostico():
                        n_tot = len(resultados_finales)
                        n_v   = sum(1 for r in resultados_finales if clasificar(r["veredicto"])[0] == "VERIFICADO")
                        n_f   = sum(1 for r in resultados_finales if clasificar(r["veredicto"])[0] == "FALSO")
                        n_e   = sum(1 for r in resultados_finales if clasificar(r["veredicto"])[0] == "ENGAÑOSO")
                        n_i   = n_tot - n_v - n_f - n_e
                        
                        _bars = [
                            ("Verificadas",    n_v, "#16a34a"),
                            ("Falsas",         n_f, "#dc2626"),
                            ("Engañosas",      n_e, "#d97706"),
                            ("Sin determinar", n_i, "#64748b"),
                        ]
                        _bh = "".join(
                            f"<div class='ath-bar-row'>"
                            f"<span class='ath-bar-label'>{bl}</span>"
                            f"<div class='ath-bar-track'>"
                            f"<div class='ath-bar-fill' style='width:{max(int((bv/n_tot)*100) if n_tot else 0, 2 if bv else 0)}%;background:{bc};'></div>"
                            f"</div>"
                            f"<span class='ath-bar-count' style='color:{bc};'>{bv}</span>"
                            f"</div>"
                            for bl, bv, bc in _bars
                        )
                        diag_ph.markdown(f"<div style='margin-bottom:14px;'>{_bh}</div>", unsafe_allow_html=True)

                    update_diagnostico()

                    async def verificar_una(idx, claim, ph):
                        try:
                            # 1. Búsqueda de evidencias
                            evidencias = await checker.buscar_en_google(claim)
                            # 2. Contraste de veredicto
                            resultado = await checker.contrastar_veredicto(claim, evidencias)
                            
                            res = {
                                "claim":     claim["text"],
                                "category":  claim["category"],
                                "veredicto": resultado["analisis"],
                                "fuentes":   resultado["urls"],
                            }
                            
                            resultados_finales[idx] = res
                            lbl, hx, _ = clasificar(res["veredicto"])
                            
                            with ph.container(border=True):
                                st.markdown(
                                    f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:2px;'>"
                                    f"<span class='ath-verdict-pill' style='background:{hx};'>{lbl}</span>"
                                    f"<span style='color:#94a3b8;font-size:0.75rem;'>{res['category']}</span>"
                                    f"<span style='margin-left:auto;font-size:0.67rem;color:#94a3b8;"
                                    f"background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;"
                                    f"padding:1px 7px;font-weight:500;'>#{idx+1}</span>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                                st.markdown(
                                    f"<p style='font-size:0.85rem;font-style:italic;color:#1e293b;"
                                    f"margin:8px 0 6px;border-left:3px solid {hx};padding-left:10px;"
                                    f"line-height:1.55;border-radius:0 4px 4px 0;'>\"{res['claim']}\"</p>",
                                    unsafe_allow_html=True,
                                )
                                with st.expander("Ver análisis de consistencia semántica", expanded=True):
                                    st.markdown(res["veredicto"])
                                if res.get("fuentes"):
                                    st.markdown("<p class='ath-section-label' style='margin-top:8px;margin-bottom:4px;'>Fuentes convalidadas</p>", unsafe_allow_html=True)
                                    st.markdown(
                                        "<div style='display:flex;flex-wrap:wrap;'>" +
                                        "".join(_source_chip(f) for f in res["fuentes"][:6]) +
                                        "</div>",
                                        unsafe_allow_html=True,
                                    )
                            update_diagnostico()
                        except Exception as exc:
                            res = {
                                "claim":     claim["text"],
                                "category":  claim["category"],
                                "veredicto": f"Error crítico: {exc}",
                                "fuentes":   [],
                            }
                            resultados_finales[idx] = res
                            with ph.container(border=True):
                                st.markdown(
                                    f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:2px;'>"
                                    f"<span class='ath-verdict-pill' style='background:#dc2626;'>ERROR</span>"
                                    f"<span style='color:#94a3b8;font-size:0.75rem;'>{claim['category']}</span>"
                                    f"<span style='margin-left:auto;font-size:0.67rem;color:#94a3b8;"
                                    f"background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;"
                                    f"padding:1px 7px;font-weight:500;'>#{idx+1}</span>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                                st.markdown(
                                    f"<p style='font-size:0.85rem;font-style:italic;color:#1e293b;"
                                    f"margin:8px 0 6px;border-left:3px solid #dc2626;padding-left:10px;"
                                    f"line-height:1.55;border-radius:0 4px 4px 0;'>\"{claim['text']}\"</p>",
                                    unsafe_allow_html=True,
                                )
                                st.error(f"❌ Error al verificar: {exc}")
                            update_diagnostico()

                    completed_count = 0
                    barra = st.progress(0, text="Iniciando contrastado de fuentes en paralelo…")

                    async def wrap_verificar(idx, claim, ph):
                        nonlocal completed_count
                        await verificar_una(idx, claim, ph)
                        completed_count += 1
                        barra.progress(completed_count / len(tasks), text=f"Completado {completed_count} de {len(tasks)}...")

                    tasks = []
                    for idx, r in enumerate(resultados):
                        if r.get("veredicto") == "PENDIENTE":
                            tasks.append(wrap_verificar(idx, st.session_state.claims[idx], placeholders_cards[idx]))
                    
                    if tasks:
                        await asyncio.gather(*tasks)
                    barra.empty()

                # Ejecutar bucle asíncrono
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                
                loop.run_until_complete(procesar_todo_async())
                st.session_state.resultados = resultados_finales

                # Guardado de métricas
                if hasattr(connector, "responses") and connector.responses:
                    st.session_state.metricas_respuestas = [
                        {
                            "model_name":    r.model_name,
                            "latency_ms":    r.latency_ms,
                            "input_tokens":  r.input_tokens,
                            "output_tokens": r.output_tokens,
                            "error":         r.error,
                        }
                        for r in connector.responses
                    ]

                # Persistencia en base de datos
                _db = cargar_db()
                _db[usuario].setdefault("history", []).append({
                    "timestamp":  datetime.now().isoformat(),
                    "input_type": st.session_state.input_type,
                    "texto":      st.session_state.texto,
                    "model_name": st.session_state.model_name,
                    "metricas":   st.session_state.metricas_respuestas or [],
                    "resultados": resultados_finales,
                })
                guardar_db(_db)
                
                st.rerun()

            else:
                _pdf_bytes = generar_pdf(texto, resultados, analyst=usuario)
                _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    label="Exportar Informe Técnico (PDF)",
                    data=_pdf_bytes,
                    file_name=f"aletheia_report_{_ts}.pdf",
                    mime="application/pdf",
                    width='stretch',
                    type="primary",
                )

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                st.markdown("<p class='ath-section-label'>Diagnóstico de Fiabilidad</p>", unsafe_allow_html=True)

                _bars = [
                    ("Verificadas",    n_v, "#16a34a"),
                    ("Falsas",         n_f, "#dc2626"),
                    ("Engañosas",      n_e, "#d97706"),
                    ("Sin determinar", n_i, "#64748b"),
                ]
                _bh = "".join(
                    f"<div class='ath-bar-row'>"
                    f"<span class='ath-bar-label'>{bl}</span>"
                    f"<div class='ath-bar-track'>"
                    f"<div class='ath-bar-fill' style='width:{max(int((bv/n_tot)*100) if n_tot else 0, 2 if bv else 0)}%;background:{bc};'></div>"
                    f"</div>"
                    f"<span class='ath-bar-count' style='color:{bc};'>{bv}</span>"
                    f"</div>"
                    for bl, bv, bc in _bars
                )
                st.markdown(f"<div style='margin-bottom:14px;'>{_bh}</div>", unsafe_allow_html=True)

                filtro = st.segmented_control(
                    "Filtro",
                    options=["Todos", "VERIFICADO", "FALSO", "ENGAÑOSO", "INDETERMINADO"],
                    default="Todos",
                    label_visibility="collapsed",
                ) or "Todos"

                st.markdown("<p class='ath-section-label' style='margin-top:14px;'>Afirmaciones Detectadas</p>", unsafe_allow_html=True)
                _shown = 0
                for i, r in enumerate(resultados, 1):
                    lbl, hx, _ = clasificar(r["veredicto"])
                    if filtro != "Todos" and lbl != filtro:
                        continue
                    _shown += 1
                    with st.container(border=True):
                        st.markdown(
                            f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:2px;'>"
                            f"<span class='ath-verdict-pill' style='background:{hx};'>{lbl}</span>"
                            f"<span style='color:#94a3b8;font-size:0.75rem;'>{r['category']}</span>"
                            f"<span style='margin-left:auto;font-size:0.67rem;color:#94a3b8;"
                            f"background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;"
                            f"padding:1px 7px;font-weight:500;'>#{i}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f"<p style='font-size:0.85rem;font-style:italic;color:#1e293b;"
                            f"margin:8px 0 6px;border-left:3px solid {hx};padding-left:10px;"
                            f"line-height:1.55;border-radius:0 4px 4px 0;'>\"{r['claim']}\"</p>",
                            unsafe_allow_html=True,
                        )
                        with st.expander("Ver análisis de consistencia semántica", expanded=False):
                            st.markdown(r["veredicto"])
                        if r.get("fuentes"):
                            st.markdown("<p class='ath-section-label' style='margin:8px 0 4px;'>Fuentes convalidadas</p>", unsafe_allow_html=True)
                            st.markdown(
                                "<div style='display:flex;flex-wrap:wrap;'>" +
                                "".join(_source_chip(f) for f in r["fuentes"][:6]) +
                                "</div>",
                                unsafe_allow_html=True,
                            )

                if _shown == 0:
                    st.info("No hay afirmaciones que coincidan con el filtro seleccionado.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HISTORIAL DE AUDITORÍAS
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "Historial de Auditorías":
    st.markdown(
        f"<p class='ath-page-title'>Repositorio de Auditorías</p>"
        f"<p class='ath-page-subtitle'>Cuadro de mando acumulado del analista <strong>{usuario}</strong>.</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    _db   = cargar_db()
    _hist = _db.get(usuario, {}).get("history", [])

    if not _hist:
        st.info("Aún no tienes auditorías registradas en tu repositorio histórico.")
        st.stop()

    _REF_MES          = "2026-05"
    _total_revisiones = len(_hist)
    _total_claims     = sum(len(h.get("resultados", [])) for h in _hist)
    _lats = [m["latency_ms"] for h in _hist for m in h.get("metricas", []) if m.get("latency_ms")]
    _lat_avg = (sum(_lats) / len(_lats) / 1000.0) if _lats else 0.0
    _rev_mes = sum(1 for h in _hist if h.get("timestamp", "").startswith(_REF_MES))

    # KPI CARDS
    st.markdown("<p class='ath-section-label'>Indicadores de Rendimiento Acumulados</p>", unsafe_allow_html=True)
    _k1, _k2, _k3, _k4 = st.columns(4)
    for _col, _val, _lbl in [
        (_k1, str(_total_revisiones), "Procesos Ejecutados"),
        (_k2, str(_total_claims),     "Afirmaciones Auditadas"),
        (_k3, f"{_lat_avg:.1f}s",     "Latencia LLM Media"),
        (_k4, str(_rev_mes),          "Procesos en Mayo 2026"),
    ]:
        _col.markdown(
            f"<div class='ath-kpi-card'>"
            f"<div class='ath-kpi-value'>{_val}</div>"
            f"<div class='ath-kpi-label'>{_lbl}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # DONUT CHART + SUMMARY
    _all_v = sum(1 for h in _hist for r in h.get("resultados", []) if clasificar(r["veredicto"])[0] == "VERIFICADO")
    _all_f = sum(1 for h in _hist for r in h.get("resultados", []) if clasificar(r["veredicto"])[0] == "FALSO")
    _all_e = sum(1 for h in _hist for r in h.get("resultados", []) if clasificar(r["veredicto"])[0] == "ENGAÑOSO")
    _all_i = _total_claims - _all_v - _all_f - _all_e

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    _pie_col, _info_col = st.columns([1.3, 0.8], gap="large")

    with _pie_col:
        st.markdown("<p class='ath-section-label'>Distribución Global de Veracidad</p>", unsafe_allow_html=True)
        _pie_df = pd.DataFrame({
            "Veredicto": ["Verificadas", "Falsas", "Engañosas", "Sin determinar"],
            "Cantidad":  [_all_v, _all_f, _all_e, _all_i],
        })
        _pie_chart = (
            alt.Chart(_pie_df)
            .mark_arc(innerRadius=65, outerRadius=120, cornerRadius=4)
            .encode(
                theta=alt.Theta("Cantidad:Q"),
                color=alt.Color(
                    "Veredicto:N",
                    scale=alt.Scale(
                        domain=["Verificadas", "Falsas", "Engañosas", "Sin determinar"],
                        range=["#16a34a", "#dc2626", "#d97706", "#94a3b8"],
                    ),
                    legend=alt.Legend(orient="right", labelFontSize=11, titleFontSize=0, symbolSize=100),
                ),
                tooltip=["Veredicto:N", "Cantidad:Q"],
            )
            .properties(height=270)
        )
        st.altair_chart(_pie_chart, width='stretch')

    with _info_col:
        st.markdown("<div style='padding-top:24px'></div>", unsafe_allow_html=True)
        st.markdown("<p class='ath-section-label'>Desglose Numérico</p>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='background:white;border:1px solid #e2e8f0;border-radius:12px;"
            f"padding:16px 18px;box-shadow:0 1px 4px rgba(0,0,0,0.04);'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"padding:7px 0;border-bottom:1px solid #f1f5f9;'>"
            f"<span style='font-size:0.82rem;color:#64748b;'>Verificadas</span>"
            f"<span style='font-size:0.9rem;font-weight:700;color:#16a34a;'>{_all_v}</span></div>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"padding:7px 0;border-bottom:1px solid #f1f5f9;'>"
            f"<span style='font-size:0.82rem;color:#64748b;'>Falsas</span>"
            f"<span style='font-size:0.9rem;font-weight:700;color:#dc2626;'>{_all_f}</span></div>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;"
            f"padding:7px 0;border-bottom:1px solid #f1f5f9;'>"
            f"<span style='font-size:0.82rem;color:#64748b;'>Engañosas</span>"
            f"<span style='font-size:0.9rem;font-weight:700;color:#d97706;'>{_all_e}</span></div>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;padding:7px 0;'>"
            f"<span style='font-size:0.82rem;color:#64748b;'>Sin determinar</span>"
            f"<span style='font-size:0.9rem;font-weight:700;color:#94a3b8;'>{_all_i}</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # HISTORY LIST
    st.divider()
    st.markdown("<p class='ath-section-label'>Historial Cronológico de Informes</p>", unsafe_allow_html=True)

    _TIPO_LABEL = {"url": "URL / Red Social", "file": "Archivo Multimedia Local", "manual": "Inyección Manual"}
    _TIPO_ICON  = {"url": "🎬", "file": "📂", "manual": "✍️"}

    for idx, reg in enumerate(reversed(_hist)):
        _ts_raw = reg.get("timestamp", "")
        try:
            _ts_dt  = datetime.fromisoformat(_ts_raw)
            _ts_fmt = _ts_dt.strftime("%d %b %Y · %H:%M")
        except Exception:
            _ts_fmt = _ts_raw[:19].replace("T", "  ")

        _tipo  = reg.get("input_type", "")
        _model = reg.get("model_name", "—")
        _res   = reg.get("resultados", [])
        _n_cls = len(_res)
        _n_v_r = sum(1 for r in _res if clasificar(r["veredicto"])[0] == "VERIFICADO")
        _n_f_r = sum(1 for r in _res if clasificar(r["veredicto"])[0] == "FALSO")
        _n_e_r = sum(1 for r in _res if clasificar(r["veredicto"])[0] == "ENGAÑOSO")

        with st.container(border=True):
            _hc1, _hc2 = st.columns([3, 1])
            with _hc1:
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:12px;'>"
                    f"<div style='background:#f1f5f9;border-radius:10px;width:42px;height:42px;"
                    f"display:flex;align-items:center;justify-content:center;font-size:1.2rem;flex-shrink:0;'>"
                    f"{_TIPO_ICON.get(_tipo, '📄')}</div>"
                    f"<div>"
                    f"<p style='font-size:0.9rem;font-weight:700;color:#0f172a;margin:0 0 2px;'>{_ts_fmt}</p>"
                    f"<p style='font-size:0.73rem;color:#94a3b8;margin:0;'>"
                    f"{_TIPO_LABEL.get(_tipo, _tipo)} · <span style='color:#64748b;font-weight:600;'>{_model}</span></p>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            with _hc2:
                _ts_file = _ts_raw[:19].replace(":", "").replace("T", "_")
                st.download_button(
                    label="Descargar PDF",
                    data=generar_pdf(reg.get("texto", ""), _res, analyst=usuario),
                    file_name=f"aletheia_archive_{_ts_file}.pdf",
                    mime="application/pdf",
                    key=f"dl_{idx}_{_ts_raw}",
                    width='stretch',
                )

            st.markdown(
                f"<div style='margin-top:10px;display:flex;align-items:center;flex-wrap:wrap;gap:6px;'>"
                f"<span style='background:#dcfce7;color:#166534;border-radius:5px;padding:3px 9px;"
                f"font-size:0.69rem;font-weight:600;'>{_n_v_r} Verificadas</span>"
                f"<span style='background:#fee2e2;color:#991b1b;border-radius:5px;padding:3px 9px;"
                f"font-size:0.69rem;font-weight:600;'>{_n_f_r} Falsas</span>"
                f"<span style='background:#fef3c7;color:#92400e;border-radius:5px;padding:3px 9px;"
                f"font-size:0.69rem;font-weight:600;'>{_n_e_r} Engañosas</span>"
                f"<span style='font-size:0.75rem;color:#94a3b8;font-weight:500;margin-left:4px;'>"
                f"{_n_cls} afirmaciones totales</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

            if _res:
                with st.expander("Inspeccionar afirmaciones del histórico", expanded=False):
                    for j, _r in enumerate(_res[:8], 1):
                        _l, _hx, _ = clasificar(_r["veredicto"])
                        st.markdown(
                            f"<div style='display:flex;gap:9px;align-items:flex-start;margin-bottom:7px;"
                            f"padding-bottom:7px;border-bottom:1px solid #f1f5f9;'>"
                            f"<span class='ath-verdict-pill' style='background:{_hx};margin-top:1px;flex-shrink:0;'>{_l}</span>"
                            f"<span style='font-size:0.8rem;color:#334155;line-height:1.45;'>\"{_r['claim']}\"</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    if len(_res) > 8:
                        st.caption(f"… y {len(_res) - 8} afirmaciones más disponibles en el PDF.")