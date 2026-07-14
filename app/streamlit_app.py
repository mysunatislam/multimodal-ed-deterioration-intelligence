from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="ED Deterioration Command Center", layout="wide")

BRAND = {
    "ink": "#14213d",
    "muted": "#667085",
    "panel": "#ffffff",
    "line": "#d9e2ec",
    "navy": "#101928",
    "blue": "#2563eb",
    "teal": "#0f766e",
    "green": "#15803d",
    "amber": "#b7791f",
    "red": "#b42318",
    "violet": "#6d28d9",
}

CHART_CONFIG = {"displayModeBar": True, "scrollZoom": True, "responsive": True}


def system_theme() -> str:
    theme_type = str(st.context.theme.get("type") or "").lower()
    if theme_type == "dark":
        return "Dark"
    return "Light"


def resolve_theme(choice: str | None) -> str:
    if choice == "Dark":
        return "Dark"
    return "Light"


def current_theme() -> str:
    return resolve_theme(str(st.session_state.get("visual_theme_choice", "Light")))


def current_motion() -> str:
    return str(st.session_state.get("motion_mode", "Immersive"))


def inject_css(theme_mode: str, motion_mode: str) -> None:
    is_dark = theme_mode == "Dark"
    is_immersive = motion_mode == "Immersive"
    theme = {
        "app_bg": "#050814" if is_dark else "#f8fbff",
        "app_bg_2": "#0b1220" if is_dark else "#ffffff",
        "app_bg_3": "#020617" if is_dark else "#edf7ff",
        "card": "#0f172a" if is_dark else "#ffffff",
        "card_2": "#111c2f" if is_dark else "#f8fbff",
        "ink": "#f8fafc" if is_dark else "#14213d",
        "muted": "#aab8cf" if is_dark else "#667085",
        "line": "rgba(148, 163, 184, 0.20)" if is_dark else "rgba(20, 33, 61, 0.10)",
        "soft_line": "rgba(148, 163, 184, 0.14)" if is_dark else "rgba(20, 33, 61, 0.08)",
        "hero": (
            "linear-gradient(120deg, #020617 0%, #0b1220 34%, #0f2f3a 68%, #051923 100%)"
            if is_dark
            else "linear-gradient(120deg, #ffffff 0%, #eef8ff 34%, #e7fbf6 68%, #f8fbff 100%)"
        ),
        "sidebar": (
            "linear-gradient(180deg, #020617 0%, #07111f 58%, #0b1f2a 100%)"
            if is_dark
            else "linear-gradient(180deg, #ffffff 0%, #f2f8ff 58%, #ecfdf7 100%)"
        ),
        "tab_active_bg": "#122033" if is_dark else "#ffffff",
        "tab_active_text": "#e5edf7" if is_dark else "#0f766e",
        "tab_hover": "rgba(45, 212, 191, 0.13)" if is_dark else "rgba(15, 118, 110, 0.08)",
        "glow": "rgba(45, 212, 191, 0.34)" if is_dark else "rgba(37, 99, 235, 0.16)",
        "glow_soft": "rgba(45, 212, 191, 0.16)" if is_dark else "rgba(15, 118, 110, 0.10)",
        "scan": "rgba(125, 211, 199, 0.18)" if is_dark else "rgba(37, 99, 235, 0.12)",
        "input": "#0b1220" if is_dark else "#ffffff",
        "input_text": "#f8fafc" if is_dark else "#14213d",
        "ambient_a": "rgba(45, 212, 191, 0.18)" if is_dark else "rgba(37, 99, 235, 0.10)",
        "ambient_b": "rgba(96, 165, 250, 0.14)" if is_dark else "rgba(45, 212, 191, 0.10)",
        "rise": "520ms" if is_immersive else "700ms",
        "glow_cycle": "4.8s" if is_immersive else "7.5s",
        "scan_cycle": "5.5s" if is_immersive else "9s",
        "hover_lift": "-5px" if is_immersive else "-2px",
    }
    st.markdown(
        f"""
        <style>
        :root {{
            --ink: {theme["ink"]};
            --muted: {theme["muted"]};
            --line: {theme["line"]};
            --panel: {theme["card"]};
            --blue: {BRAND["blue"]};
            --teal: {BRAND["teal"]};
            --green: {BRAND["green"]};
            --amber: {BRAND["amber"]};
            --red: {BRAND["red"]};
            --violet: {BRAND["violet"]};
            --app-bg: {theme["app_bg"]};
            --app-bg-2: {theme["app_bg_2"]};
            --app-bg-3: {theme["app_bg_3"]};
            --card: {theme["card"]};
            --card-2: {theme["card_2"]};
            --soft-line: {theme["soft_line"]};
            --hero-bg: {theme["hero"]};
            --sidebar-bg: {theme["sidebar"]};
            --tab-active-bg: {theme["tab_active_bg"]};
            --tab-active-text: {theme["tab_active_text"]};
            --tab-hover: {theme["tab_hover"]};
            --glow: {theme["glow"]};
            --glow-soft: {theme["glow_soft"]};
            --scan: {theme["scan"]};
            --input-bg: {theme["input"]};
            --input-text: {theme["input_text"]};
            --ambient-a: {theme["ambient_a"]};
            --ambient-b: {theme["ambient_b"]};
            --rise-speed: {theme["rise"]};
            --glow-cycle: {theme["glow_cycle"]};
            --scan-cycle: {theme["scan_cycle"]};
            --hover-lift: {theme["hover_lift"]};
        }}
        @keyframes pageRise {{
            from {{ opacity: 0; transform: translateY(12px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes gradientDrift {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        @keyframes softPulse {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.28); }}
            50% {{ box-shadow: 0 0 0 8px rgba(45, 212, 191, 0); }}
        }}
        @keyframes scanLine {{
            0% {{ transform: translateX(-120%); opacity: 0; }}
            18% {{ opacity: 0.65; }}
            55% {{ opacity: 0.18; }}
            100% {{ transform: translateX(150%); opacity: 0; }}
        }}
        @keyframes fillBar {{
            from {{ transform: scaleX(0); }}
            to {{ transform: scaleX(1); }}
        }}
        @keyframes floatCard {{
            0%, 100% {{ transform: translateY(0); }}
            50% {{ transform: translateY(-4px); }}
        }}
        @keyframes spinRing {{
            from {{ transform: rotate(0deg); }}
            to {{ transform: rotate(360deg); }}
        }}
        @keyframes glowBreath {{
            0%, 100% {{ box-shadow: 0 16px 44px var(--glow-soft); }}
            50% {{ box-shadow: 0 24px 78px var(--glow), 0 0 28px var(--glow-soft); }}
        }}
        .stApp {{
            background:
                linear-gradient(180deg, #eef4fb 0%, #f8fafc 34%, #ffffff 100%);
            color: var(--ink);
        }}
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 3.5rem;
            max-width: 1560px;
            animation: pageRise var(--rise-speed) ease-out both;
        }}
        [data-testid="stSidebar"] {{
            background:
                linear-gradient(180deg, #0b1220 0%, #111c2f 58%, #12263c 100%);
            color: #e5edf7;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {{
            color: #d7e3f2 !important;
        }}
        [data-testid="stSidebar"] input {{
            background: #17243a;
            color: #f8fbff;
            border: 1px solid #344761;
            border-radius: 8px;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
            border-top: 1px solid rgba(255, 255, 255, 0.10);
            padding-top: 12px;
        }}
        .hero {{
            border: 1px solid rgba(16, 25, 40, 0.18);
            border-radius: 8px;
            padding: 28px;
            background:
                linear-gradient(120deg, #101928 0%, #17344a 36%, #0f766e 68%, #102a43 100%);
            background-size: 220% 220%;
            box-shadow: 0 24px 70px rgba(16, 25, 40, 0.18);
            margin-bottom: 16px;
            overflow: hidden;
            position: relative;
            animation: gradientDrift 14s ease infinite;
        }}
        .hero::after {{
            content: "";
            position: absolute;
            inset: 0;
            width: 38%;
            background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.13), transparent);
            pointer-events: none;
            animation: scanLine var(--scan-cycle) ease-in-out infinite;
        }}
        .hero-layout {{
            display: grid;
            grid-template-columns: minmax(0, 1.6fr) minmax(300px, 0.7fr);
            gap: 24px;
            align-items: stretch;
            position: relative;
            z-index: 1;
        }}
        .hero .hero-title {{
            font-size: 2.18rem;
            line-height: 1.1;
            font-weight: 800;
            letter-spacing: 0;
            margin: 0;
            color: #ffffff !important;
            text-shadow: 0 2px 22px rgba(0, 0, 0, 0.18);
        }}
        .hero .hero-subtitle {{
            font-size: 0.98rem;
            color: #e5edf7 !important;
            max-width: 890px;
            margin-top: 10px;
            margin-bottom: 0;
        }}
        .hero .hero-kicker {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 800;
            color: #7dd3c7 !important;
            margin-bottom: 9px;
        }}
        .hero-aside {{
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 8px;
            padding: 18px;
            background: rgba(255, 255, 255, 0.10);
            backdrop-filter: blur(6px);
            animation: floatCard 7s ease-in-out infinite;
            transition: transform 180ms ease, border-color 180ms ease, background 180ms ease;
        }}
        .hero-aside:hover {{
            transform: translateY(-4px);
            border-color: rgba(125, 211, 199, 0.42);
            background: rgba(255, 255, 255, 0.14);
        }}
        .aside-label {{
            color: #b9cce2;
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }}
        .aside-score {{
            color: #ffffff;
            font-size: 3rem;
            font-weight: 850;
            line-height: 1;
            margin-top: 10px;
        }}
        .aside-caption {{
            color: #d7e3f2;
            font-size: 0.86rem;
            margin-top: 6px;
        }}
        .signal-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
            margin-top: 18px;
        }}
        .signal-card {{
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 8px;
            padding: 10px;
            background: rgba(255, 255, 255, 0.08);
            transition: transform 160ms ease, background 160ms ease, border-color 160ms ease;
        }}
        .signal-card:hover {{
            transform: translateY(-3px);
            background: rgba(255, 255, 255, 0.13);
            border-color: rgba(125, 211, 199, 0.40);
        }}
        .signal-card strong {{
            display: block;
            color: #ffffff;
            font-size: 0.9rem;
        }}
        .signal-card span {{
            display: block;
            color: #c7d7ea;
            font-size: 0.75rem;
            margin-top: 3px;
        }}
        .workflow {{
            display: grid;
            grid-template-columns: repeat(5, minmax(120px, 1fr));
            gap: 10px;
            margin-top: 22px;
        }}
        .workflow-step {{
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 8px;
            padding: 10px 12px;
            background: rgba(255, 255, 255, 0.08);
            transition: transform 160ms ease, border-color 160ms ease, background 160ms ease;
        }}
        .workflow-step:hover, .workflow-step.active {{
            transform: translateY(-4px);
            border-color: rgba(125, 211, 199, 0.48);
            background: rgba(125, 211, 199, 0.16);
        }}
        .workflow-step.active {{
            box-shadow: inset 0 -3px 0 #2dd4bf, 0 12px 24px rgba(0, 0, 0, 0.14);
        }}
        .workflow-step strong {{
            display: block;
            color: #ffffff;
            font-size: 0.86rem;
        }}
        .workflow-step span {{
            color: #c7d7ea;
            font-size: 0.76rem;
        }}
        .artifact-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 7px;
            margin-top: 16px;
        }}
        .focus-panel {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background:
                linear-gradient(135deg, #ffffff 0%, #f8fbff 58%, #eefaf8 100%);
            box-shadow: 0 16px 42px rgba(20, 33, 61, 0.08);
            padding: 16px 18px;
            margin: 0 0 16px 0;
            display: grid;
            grid-template-columns: minmax(0, 1.45fr) minmax(260px, 0.75fr);
            gap: 18px;
            align-items: center;
            animation: pageRise 580ms ease-out both;
        }}
        .focus-kicker {{
            color: var(--teal);
            font-size: 0.70rem;
            font-weight: 850;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }}
        .focus-title {{
            color: var(--ink);
            font-size: 1.18rem;
            font-weight: 900;
            line-height: 1.18;
            margin-top: 6px;
        }}
        .focus-copy {{
            color: #40546f;
            font-size: 0.88rem;
            line-height: 1.45;
            margin-top: 7px;
        }}
        .focus-metrics {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 9px;
        }}
        .focus-metric {{
            border: 1px solid rgba(20, 33, 61, 0.08);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.76);
            padding: 11px 12px;
            transition: transform 150ms ease, box-shadow 150ms ease;
        }}
        .focus-metric:hover {{
            transform: translateY(-3px);
            box-shadow: 0 12px 26px rgba(20, 33, 61, 0.08);
        }}
        .focus-metric span {{
            color: var(--muted);
            display: block;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }}
        .focus-metric strong {{
            color: var(--ink);
            display: block;
            font-size: 1.12rem;
            font-weight: 900;
            margin-top: 7px;
        }}
.focus-orbit {{
            width: 100%;
            min-height: 76px;
            grid-column: 1 / -1;
            border-radius: 8px;
            border: 1px dashed rgba(15, 118, 110, 0.24);
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(15, 118, 110, 0.05);
            position: relative;
            overflow: hidden;
        }}
        .focus-orbit::before {{
            content: "";
            width: 34px;
            height: 34px;
            border-radius: 999px;
            border: 7px solid rgba(37, 99, 235, 0.16);
            border-top-color: var(--teal);
            animation: spinRing 1.7s linear infinite;
        }}
        .focus-orbit span {{
            position: absolute;
            bottom: 10px;
            color: #40546f;
            font-size: 0.75rem;
            font-weight: 800;
        }}
        .spotlight-panel {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background:
                linear-gradient(135deg, #ffffff 0%, #f8fbff 56%, #f0fdfa 100%);
            padding: 17px;
            margin: 4px 0 16px 0;
            box-shadow: 0 14px 36px rgba(20, 33, 61, 0.07);
            animation: pageRise 560ms ease-out both;
        }}
        .spotlight-title {{
            color: var(--ink);
            font-size: 1.04rem;
            font-weight: 900;
            line-height: 1.2;
        }}
        .spotlight-copy {{
            color: #40546f;
            font-size: 0.86rem;
            line-height: 1.45;
            margin-top: 6px;
        }}
        .spotlight-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(120px, 1fr));
            gap: 10px;
            margin-top: 14px;
        }}
        .spotlight-metric {{
            border: 1px solid rgba(20, 33, 61, 0.08);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.78);
            padding: 11px 12px;
            transition: transform 150ms ease, box-shadow 150ms ease;
        }}
        .spotlight-metric:hover {{
            transform: translateY(-3px);
            box-shadow: 0 10px 24px rgba(20, 33, 61, 0.08);
        }}
        .spotlight-metric span {{
            color: var(--muted);
            display: block;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.07em;
            text-transform: uppercase;
        }}
        .spotlight-metric strong {{
            color: var(--ink);
            display: block;
            font-size: 1.18rem;
            font-weight: 900;
            margin-top: 7px;
        }}
        .evidence-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(170px, 1fr));
            gap: 12px;
            margin: 4px 0 16px 0;
        }}
        .evidence-item {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background: #ffffff;
            padding: 14px 15px;
            box-shadow: 0 12px 28px rgba(20, 33, 61, 0.06);
            animation: pageRise var(--rise-speed) ease-out both;
            transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
        }}
        .evidence-item:hover {{
            transform: translateY(-4px);
            border-color: rgba(15, 118, 110, 0.26);
            box-shadow: 0 18px 38px rgba(20, 33, 61, 0.10);
        }}
        .evidence-item span {{
            color: var(--muted);
            font-size: 0.76rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}
        .evidence-item strong {{
            display: block;
            color: var(--ink);
            font-size: 1.05rem;
            line-height: 1.2;
            margin-top: 8px;
            overflow-wrap: anywhere;
        }}
        .evidence-item small {{
            display: block;
            color: var(--muted);
            font-size: 0.78rem;
            margin-top: 5px;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(170px, 1fr));
            gap: 14px;
            margin-bottom: 16px;
        }}
        .kpi-card {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background: #ffffff;
            padding: 17px 17px 15px 17px;
            box-shadow: 0 12px 30px rgba(20, 33, 61, 0.07);
            border-top: 0;
            min-height: 116px;
            position: relative;
            overflow: hidden;
            animation: pageRise var(--rise-speed) ease-out both;
            transition: transform 170ms ease, box-shadow 170ms ease, border-color 170ms ease;
        }}
        .kpi-card:hover {{
            transform: translateY(var(--hover-lift));
            border-color: color-mix(in srgb, var(--accent, var(--blue)) 44%, transparent);
            box-shadow: 0 20px 46px rgba(20, 33, 61, 0.12);
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            inset: 0 auto 0 0;
            width: 5px;
            background: var(--accent, var(--blue));
        }}
        .kpi-label {{
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .kpi-value {{
            color: var(--ink);
            font-size: 2rem;
            font-weight: 850;
            line-height: 1.0;
            margin-top: 10px;
        }}
        .kpi-caption {{
            color: var(--muted);
            font-size: 0.82rem;
            margin-top: 8px;
        }}
        .section-title {{
            font-size: 1.06rem;
            line-height: 1.2;
            font-weight: 850;
            color: var(--ink);
            margin: 10px 0 12px 0;
        }}
        .panel {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background: #ffffff;
            padding: 18px;
            box-shadow: 0 12px 30px rgba(20, 33, 61, 0.06);
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            border-radius: 999px;
            padding: 6px 10px;
            font-size: 0.78rem;
            font-weight: 800;
            border: 1px solid rgba(255, 255, 255, 0.18);
            background: rgba(255, 255, 255, 0.10);
            color: #ffffff;
            transition: transform 150ms ease, background 150ms ease;
        }}
        .status-pill:hover {{
            transform: translateY(-2px);
            background: rgba(255, 255, 255, 0.16);
        }}
        .status-dot {{
            height: 8px;
            width: 8px;
            border-radius: 999px;
            background: var(--green);
            display: inline-block;
            animation: softPulse 2.4s ease-in-out infinite;
        }}
        .status-missing .status-dot {{
            background: var(--amber);
        }}
        .risk-row {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background: #ffffff;
            padding: 11px 13px;
            margin-bottom: 8px;
            box-shadow: 0 8px 18px rgba(20, 33, 61, 0.05);
            transition: transform 150ms ease, box-shadow 150ms ease, border-color 150ms ease;
        }}
        .risk-row:hover {{
            transform: translateX(4px);
            border-color: rgba(180, 35, 24, 0.20);
            box-shadow: 0 12px 28px rgba(20, 33, 61, 0.09);
        }}
        .risk-label {{
            font-weight: 800;
            color: var(--ink);
            font-size: 0.9rem;
        }}
        .risk-value {{
            float: right;
            font-weight: 850;
            color: var(--red);
        }}
        .risk-track {{
            height: 8px;
            background: #e7edf4;
            border-radius: 999px;
            margin-top: 9px;
            overflow: hidden;
        }}
        .risk-bar {{
            height: 8px;
            background: linear-gradient(90deg, var(--teal), var(--amber), var(--red));
            transform-origin: left center;
            animation: fillBar 850ms cubic-bezier(.2, .8, .2, 1) both;
        }}
        .sidebar-brand {{
            font-size: 1.1rem;
            line-height: 1.15;
            font-weight: 850;
            color: #ffffff;
            margin-bottom: 6px;
        }}
        .sidebar-caption {{
            color: #9fb3cc;
            font-size: 0.82rem;
            margin-bottom: 16px;
        }}
        .sidebar-hero-card {{
            border: 1px solid rgba(125, 211, 199, 0.28);
            border-radius: 8px;
            background:
                linear-gradient(135deg, rgba(15, 118, 110, 0.34), rgba(37, 99, 235, 0.12));
            padding: 14px;
            margin-bottom: 14px;
            box-shadow: 0 16px 34px rgba(0, 0, 0, 0.18);
            animation: pageRise var(--rise-speed) ease-out both;
            transition: transform 170ms ease, border-color 170ms ease;
        }}
        .sidebar-hero-card:hover {{
            transform: translateY(-3px);
            border-color: rgba(125, 211, 199, 0.50);
        }}
        [data-testid="stSidebar"] .sidebar-eyebrow {{
            color: #7dd3c7 !important;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.10em;
            text-transform: uppercase;
        }}
        [data-testid="stSidebar"] .sidebar-title {{
            color: #ffffff !important;
            font-size: 1.16rem;
            line-height: 1.14;
            font-weight: 900;
            margin-top: 8px;
        }}
        [data-testid="stSidebar"] .sidebar-copy {{
            color: #c7d7ea !important;
            font-size: 0.78rem;
            line-height: 1.45;
            margin-top: 9px;
        }}
        .sidebar-section-label {{
            color: #93c5fd !important;
            font-size: 0.70rem;
            font-weight: 850;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            margin: 16px 0 8px 0;
        }}
        .sidebar-progress-card {{
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.07);
            padding: 12px;
            margin: 10px 0 10px 0;
            animation: pageRise var(--rise-speed) ease-out both;
        }}
        .sidebar-progress-top {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 8px;
        }}
        [data-testid="stSidebar"] .sidebar-progress-title {{
            color: #ffffff !important;
            font-size: 0.84rem;
            font-weight: 850;
        }}
        [data-testid="stSidebar"] .sidebar-progress-score {{
            color: #7dd3c7 !important;
            font-size: 0.90rem;
            font-weight: 900;
        }}
        .sidebar-progress-track {{
            height: 8px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.14);
            overflow: hidden;
            margin-top: 10px;
        }}
        .sidebar-progress-fill {{
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(90deg, #38bdf8, #2dd4bf, #22c55e);
            transform-origin: left center;
            animation: fillBar 900ms cubic-bezier(.2, .8, .2, 1) both;
        }}
        .sidebar-metric-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
            margin: 10px 0 12px 0;
        }}
        .sidebar-metric {{
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.07);
            padding: 10px;
            min-height: 78px;
            transition: transform 150ms ease, background 150ms ease, border-color 150ms ease;
        }}
        .sidebar-metric:hover {{
            transform: translateY(-3px);
            background: rgba(255, 255, 255, 0.11);
            border-color: rgba(125, 211, 199, 0.30);
        }}
        [data-testid="stSidebar"] .sidebar-metric span {{
            color: #9fb3cc !important;
            font-size: 0.66rem;
            font-weight: 850;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }}
        [data-testid="stSidebar"] .sidebar-metric strong {{
            display: block;
            color: #ffffff !important;
            font-size: 1.08rem;
            line-height: 1.05;
            margin-top: 7px;
            overflow-wrap: anywhere;
        }}
        [data-testid="stSidebar"] .sidebar-metric small {{
            display: block;
            color: #b9cce2 !important;
            font-size: 0.68rem;
            margin-top: 5px;
        }}
        .sidebar-impact-card {{
            border: 1px solid rgba(125, 211, 199, 0.25);
            border-radius: 8px;
            background: rgba(15, 118, 110, 0.16);
            padding: 12px;
            margin: 10px 0 12px 0;
            animation: pageRise var(--rise-speed) ease-out both;
            transition: transform 160ms ease, background 160ms ease, border-color 160ms ease;
        }}
        .sidebar-impact-card:hover {{
            transform: translateY(-3px);
            background: rgba(15, 118, 110, 0.22);
            border-color: rgba(125, 211, 199, 0.42);
        }}
        [data-testid="stSidebar"] .sidebar-impact-card strong {{
            display: block;
            color: #ffffff !important;
            font-size: 0.92rem;
            line-height: 1.2;
        }}
        [data-testid="stSidebar"] .sidebar-impact-card span {{
            display: block;
            color: #c7d7ea !important;
            font-size: 0.76rem;
            line-height: 1.42;
            margin-top: 7px;
        }}
        .sidebar-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 8px;
        }}
        [data-testid="stSidebar"] .sidebar-chip {{
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 999px;
            color: #e5edf7 !important;
            background: rgba(255, 255, 255, 0.07);
            font-size: 0.68rem;
            font-weight: 800;
            padding: 5px 8px;
        }}
        [data-testid="stSidebar"] [data-testid="stSlider"] {{
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.12);
            box-shadow: none;
        }}
        [data-testid="stSidebar"] details {{
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.04);
            padding: 2px 8px 8px 8px;
        }}
        div[data-testid="stDataFrame"] {{
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid rgba(20, 33, 61, 0.08);
            box-shadow: 0 10px 24px rgba(20, 33, 61, 0.05);
        }}
        [data-testid="stPlotlyChart"] {{
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            background: #ffffff;
            padding: 8px 8px 2px 8px;
            box-shadow: 0 12px 30px rgba(20, 33, 61, 0.06);
            animation: pageRise var(--rise-speed) ease-out both;
            transition: transform 180ms ease, box-shadow 180ms ease;
        }}
        [data-testid="stPlotlyChart"]:hover {{
            transform: translateY(-3px);
            box-shadow: 0 18px 42px rgba(20, 33, 61, 0.10);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid rgba(20, 33, 61, 0.10);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            padding: 10px 14px;
            font-weight: 750;
            transition: background 150ms ease, transform 150ms ease, color 150ms ease;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            transform: translateY(-2px);
            background: rgba(15, 118, 110, 0.08);
        }}
        .stTabs [data-baseweb="tab"] p {{
            color: var(--ink) !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: #101928;
            color: #ffffff;
        }}
        .stTabs [aria-selected="true"] p {{
            color: #ffffff !important;
        }}
        [data-testid="stSlider"] {{
            background: #ffffff;
            border: 1px solid rgba(20, 33, 61, 0.10);
            border-radius: 8px;
            padding: 10px 14px 4px 14px;
            box-shadow: 0 10px 24px rgba(20, 33, 61, 0.05);
            transition: transform 150ms ease, box-shadow 150ms ease;
        }}
        [data-testid="stSlider"]:hover {{
            transform: translateY(-2px);
            box-shadow: 0 14px 34px rgba(20, 33, 61, 0.08);
        }}
        [data-testid="stAlert"] {{
            border-radius: 8px;
        }}
        button {{
            transition: transform 140ms ease, box-shadow 140ms ease, border-color 140ms ease;
        }}
        button:hover {{
            transform: translateY(-2px);
        }}
        html,
        body,
        #root,
        [data-testid="stAppViewContainer"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"] {{
            background: var(--app-bg) !important;
        }}
        .visual-command {{
            border: 1px solid var(--line);
            border-radius: 8px;
            background:
                radial-gradient(circle at 0% 0%, var(--ambient-a), transparent 36%),
                linear-gradient(135deg, var(--card) 0%, var(--card-2) 100%);
            box-shadow: 0 18px 54px var(--glow-soft);
            padding: 14px 16px;
            margin-bottom: 16px;
            animation: pageRise var(--rise-speed) ease-out both, glowBreath var(--glow-cycle) ease-in-out infinite;
        }}
        .visual-command-title {{
            color: var(--ink);
            font-size: 0.95rem;
            font-weight: 900;
            line-height: 1.2;
        }}
        .visual-command-copy {{
            color: var(--muted);
            font-size: 0.78rem;
            line-height: 1.4;
            margin-top: 4px;
        }}
        .theme-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 7px;
            margin-top: 10px;
        }}
        .theme-chip {{
            border: 1px solid var(--line);
            border-radius: 999px;
            color: var(--ink);
            background: color-mix(in srgb, var(--card-2) 78%, transparent);
            font-size: 0.72rem;
            font-weight: 850;
            padding: 6px 9px;
        }}
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {{
            background:
                radial-gradient(circle at 8% 0%, var(--ambient-a), transparent 30%),
                radial-gradient(circle at 86% 10%, var(--ambient-b), transparent 32%),
                linear-gradient(180deg, var(--app-bg) 0%, var(--app-bg-2) 58%, var(--app-bg-3) 100%) !important;
            color: var(--ink) !important;
        }}
        .stApp::before,
        .stApp::after {{
            content: "";
            position: fixed;
            pointer-events: none;
            z-index: 0;
            width: 42vw;
            height: 42vw;
            border-radius: 999px;
            filter: blur(70px);
            opacity: 0.55;
            animation: floatCard 10s ease-in-out infinite;
        }}
        .stApp::before {{
            top: -16vw;
            right: -10vw;
            background: var(--ambient-a);
        }}
        .stApp::after {{
            bottom: -18vw;
            left: 8vw;
            background: var(--ambient-b);
            animation-delay: -4s;
        }}
        .block-container {{
            position: relative;
            z-index: 1;
        }}
        [data-testid="stHeader"] {{
            border-bottom: 1px solid var(--soft-line);
        }}
        [data-testid="stSidebar"] {{
            background: var(--sidebar-bg) !important;
            color: var(--ink) !important;
            border-right: 1px solid var(--line) !important;
        }}
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] summary {{
            color: var(--ink) !important;
        }}
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background: var(--input-bg) !important;
            color: var(--input-text) !important;
            border-color: var(--line) !important;
        }}
        .hero {{
            background: var(--hero-bg) !important;
            background-size: 220% 220% !important;
            border-color: var(--line) !important;
            animation: gradientDrift 14s ease infinite, glowBreath var(--glow-cycle) ease-in-out infinite !important;
        }}
        .hero::after {{
            background: linear-gradient(90deg, transparent, var(--scan), transparent) !important;
        }}
        .hero .hero-title,
        .hero .hero-subtitle,
        .workflow-step strong,
        .workflow-step span,
        .signal-card strong,
        .signal-card span,
        .aside-label,
        .aside-score,
        .aside-caption {{
            color: var(--ink) !important;
        }}
        .hero .hero-kicker {{
            color: var(--teal) !important;
        }}
        .hero-aside,
        .signal-card,
        .workflow-step,
        .status-pill,
        .sidebar-hero-card,
        .sidebar-progress-card,
        .sidebar-metric,
        .sidebar-impact-card,
        [data-testid="stSidebar"] details {{
            background: color-mix(in srgb, var(--card) 82%, transparent) !important;
            border-color: var(--line) !important;
            color: var(--ink) !important;
        }}
        .focus-panel,
        .spotlight-panel,
        .evidence-item,
        .kpi-card,
        .panel,
        .risk-row,
        .focus-metric,
        .spotlight-metric,
        [data-testid="stPlotlyChart"],
        [data-testid="stSlider"],
        div[data-testid="stDataFrame"] {{
            background: var(--card) !important;
            border-color: var(--line) !important;
            box-shadow: 0 16px 42px var(--glow-soft) !important;
        }}
        .focus-panel,
        .spotlight-panel {{
            background:
                radial-gradient(circle at 100% 0%, var(--glow-soft), transparent 38%),
                var(--card) !important;
        }}
        .kpi-card:hover,
        .evidence-item:hover,
        .spotlight-metric:hover,
        .focus-metric:hover,
        [data-testid="stPlotlyChart"]:hover,
        .sidebar-metric:hover,
        .sidebar-impact-card:hover {{
            box-shadow: 0 22px 64px var(--glow) !important;
        }}
        .kpi-value,
        .section-title,
        .risk-label,
        .focus-title,
        .spotlight-title,
        .focus-metric strong,
        .spotlight-metric strong,
        .evidence-item strong,
        .sidebar-title,
        [data-testid="stMarkdownContainer"] p {{
            color: var(--ink) !important;
        }}
        .kpi-caption,
        .focus-copy,
        .spotlight-copy,
        .evidence-item small,
        .focus-metric span,
        .spotlight-metric span,
        .sidebar-copy {{
            color: var(--muted) !important;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            background: transparent !important;
            border-bottom: 1px solid var(--line) !important;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            color: var(--muted) !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background: var(--tab-hover) !important;
            border-color: var(--line) !important;
            box-shadow: 0 10px 28px var(--glow-soft);
        }}
        .stTabs [data-baseweb="tab"] p {{
            color: var(--muted) !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: var(--tab-active-bg) !important;
            border-color: color-mix(in srgb, var(--teal) 36%, var(--line)) !important;
            box-shadow: 0 0 0 1px var(--line), 0 0 24px var(--glow) !important;
            animation: glowBreath var(--glow-cycle) ease-in-out infinite;
        }}
        .stTabs [aria-selected="true"] p {{
            color: var(--tab-active-text) !important;
            font-weight: 850 !important;
        }}
        [data-testid="stSidebar"] .sidebar-eyebrow,
        .focus-kicker,
        .sidebar-section-label {{
            color: var(--teal) !important;
        }}
        [data-testid="stSidebar"] .sidebar-metric strong,
        [data-testid="stSidebar"] .sidebar-impact-card strong,
        [data-testid="stSidebar"] .sidebar-progress-title,
        [data-testid="stSidebar"] .sidebar-progress-score {{
            color: var(--ink) !important;
        }}
        [data-testid="stSidebar"] .sidebar-metric span,
        [data-testid="stSidebar"] .sidebar-metric small,
        [data-testid="stSidebar"] .sidebar-impact-card span,
        [data-testid="stSidebar"] .sidebar-chip {{
            color: var(--muted) !important;
        }}
        .sidebar-progress-track,
        .risk-track {{
            background: color-mix(in srgb, var(--muted) 18%, transparent) !important;
        }}
        div[data-testid="stDataFrame"] * {{
            color: var(--ink) !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                animation-duration: 1ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 1ms !important;
            }}
        }}
        @media (max-width: 900px) {{
            .hero-layout, .workflow, .kpi-grid, .evidence-strip, .focus-panel, .spotlight-grid {{
                grid-template-columns: 1fr;
            }}
            .hero .hero-title {{
                font-size: 1.55rem;
            }}
            .hero {{
                padding: 20px;
            }}
            .signal-grid {{
                grid-template-columns: 1fr;
            }}
            .focus-metrics {{
                grid-template-columns: 1fr;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict[str, Any] | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return pd.read_csv(file_path)


def fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def pct(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return f"{number * 100:.{digits}f}%"


def safe_text(value: Any) -> str:
    return html.escape(str(value))


def init_visual_state() -> None:
    if "visual_theme_choice" not in st.session_state:
        legacy_theme = st.session_state.get("visual_theme")
        st.session_state.visual_theme_choice = legacy_theme if legacy_theme in {"Light", "Dark"} else "Light"
    if st.session_state.visual_theme_choice not in {"Light", "Dark"}:
        st.session_state.visual_theme_choice = "Light"
    if "motion_mode" not in st.session_state:
        st.session_state.motion_mode = "Immersive"


def render_visual_command_bar(resolved_theme: str) -> None:
    theme_choice = str(st.session_state.get("visual_theme_choice", "System"))
    motion_mode = current_motion()
    st.markdown(
        (
            '<div class="visual-command">'
            '<div class="visual-command-title">Visual Command</div>'
            '<div class="visual-command-copy">Theme, motion, and canvas atmosphere are controlled here.</div>'
            '<div class="theme-chip-row">'
            f'<span class="theme-chip">Resolved {safe_text(resolved_theme)}</span>'
            f'<span class="theme-chip">Mode {safe_text(theme_choice)}</span>'
            f'<span class="theme-chip">Motion {safe_text(motion_mode)}</span>'
            "</div></div>"
        ),
        unsafe_allow_html=True,
    )
    left, middle, right = st.columns([1.2, 1.0, 1.4], gap="large")
    with left:
        st.segmented_control(
            "Visual theme",
            ["System", "Light", "Dark"],
            key="visual_theme_choice",
            help="System follows the Streamlit/browser theme; Light and Dark force the whole dashboard canvas.",
        )
    with middle:
        st.segmented_control(
            "Motion",
            ["Calm", "Immersive"],
            key="motion_mode",
            help="Controls glow intensity and animation timing.",
        )
    with right:
        st.caption(f"Active canvas: {resolved_theme} theme with {motion_mode.lower()} motion.")


def kpi_card(label: str, value: str, caption: str, color: str) -> str:
    return (
        f'<div class="kpi-card" style="--accent:{color};">'
        f'<div class="kpi-label">{safe_text(label)}</div>'
        f'<div class="kpi-value">{safe_text(value)}</div>'
        f'<div class="kpi-caption">{safe_text(caption)}</div>'
        "</div>"
    )


def section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{safe_text(text)}</div>', unsafe_allow_html=True)


def fig_style(fig: go.Figure, height: int = 430) -> go.Figure:
    is_dark = current_theme() == "Dark"
    chart_ink = "#f8fafc" if is_dark else BRAND["ink"]
    chart_grid = "#243044" if is_dark else "#edf2f7"
    hover_bg = "#020617" if is_dark else "#101928"
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=chart_ink, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor=hover_bg, font_color="#ffffff", bordercolor="#2dd4bf"),
        hovermode="closest",
        transition=dict(duration=450, easing="cubic-in-out"),
    )
    fig.update_xaxes(showgrid=True, gridcolor=chart_grid, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=chart_grid, zeroline=False)
    return fig


def status_pill(label: str, available: bool) -> str:
    klass = "status-pill" if available else "status-pill status-missing"
    status = "ready" if available else "missing"
    return f'<span class="{klass}"><span class="status-dot"></span>{safe_text(label)} {status}</span>'


def get_probability_columns(predictions: pd.DataFrame) -> tuple[list[str], str]:
    calibrated_columns = [column for column in predictions.columns if column.startswith("calibrated_prob_")]
    raw_columns = [column for column in predictions.columns if column.startswith("prob_")]
    if calibrated_columns:
        return calibrated_columns, "calibrated_prob_"
    return raw_columns, "prob_"


def compact_target(value: Any, max_chars: int = 34) -> str:
    text = str(value)
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 1]}..."


def evidence_strip(
    by_target: pd.DataFrame,
    predictions: pd.DataFrame,
    calibration: dict[str, Any] | None,
    utility: pd.DataFrame | None,
) -> str:
    top_target = by_target.sort_values("average_precision", ascending=False).iloc[0]
    common_target = by_target.sort_values("prevalence", ascending=False).iloc[0]
    risk_cols, _ = get_probability_columns(predictions)
    median_peak_risk = predictions[risk_cols].max(axis=1).median() if risk_cols else np.nan
    useful_targets = (
        int((utility["useful_threshold_count"] > 0).sum()) if utility is not None and not utility.empty else 0
    )
    calibration_delta = "not loaded"
    if calibration:
        raw = calibration.get("test_macro_raw_brier")
        calibrated = calibration.get("test_macro_calibrated_brier")
        try:
            calibration_delta = f"{float(raw) - float(calibrated):+.3f} Brier delta"
        except (TypeError, ValueError):
            calibration_delta = "loaded"
    items = [
        (
            "Strongest endpoint",
            compact_target(top_target["target"]),
            f"AUPRC {fmt(top_target['average_precision'])}",
        ),
        (
            "Most common event",
            compact_target(common_target["target"]),
            f"Prevalence {pct(common_target['prevalence'])}",
        ),
        ("Median peak risk", pct(median_peak_risk), "highest patient-level probability"),
        ("Decision utility", f"{useful_targets} targets", calibration_delta),
    ]
    return (
        '<div class="evidence-strip">'
        + "".join(
            (
                '<div class="evidence-item">'
                f"<span>{safe_text(label)}</span>"
                f"<strong>{safe_text(value)}</strong>"
                f"<small>{safe_text(caption)}</small>"
                "</div>"
            )
            for label, value, caption in items
        )
        + "</div>"
    )


def risk_rows(risk: pd.DataFrame) -> str:
    rows = []
    for _, row in risk.head(8).iterrows():
        value = max(0.0, min(1.0, float(row["risk"])))
        rows.append(
            (
                '<div class="risk-row">'
                f'<span class="risk-label">{safe_text(row["target"])}</span>'
                f'<span class="risk-value">{pct(value)}</span>'
                '<div class="risk-track">'
                f'<div class="risk-bar" style="width:{value * 100:.1f}%;"></div>'
                "</div></div>"
            )
        )
    return "".join(rows)


def spotlight_metric(label: str, value: str) -> str:
    return (
        '<div class="spotlight-metric">'
        f"<span>{safe_text(label)}</span>"
        f"<strong>{safe_text(value)}</strong>"
        "</div>"
    )


def render_target_spotlight(
    target_row: pd.Series,
    predictions: pd.DataFrame,
    alert_threshold: int,
) -> None:
    target = str(target_row["target"])
    probability_columns, prefix = get_probability_columns(predictions)
    target_column = f"{prefix}{target}"
    risk_review_count = "n/a"
    peak_text = "n/a"
    median_text = "n/a"
    if target_column in probability_columns:
        target_risk = predictions[target_column].dropna()
        risk_review_count = str(int((target_risk >= alert_threshold / 100).sum()))
        peak_text = pct(target_risk.max())
        median_text = pct(target_risk.median())
    metrics = [
        spotlight_metric("AUROC", fmt(target_row.get("auroc"))),
        spotlight_metric("AUPRC", fmt(target_row.get("average_precision"))),
        spotlight_metric("Prevalence", pct(target_row.get("prevalence"))),
        spotlight_metric(f">= {alert_threshold}%", risk_review_count),
        spotlight_metric("Median risk", median_text),
        spotlight_metric("Peak risk", peak_text),
    ]
    st.markdown(
        (
            '<div class="spotlight-panel">'
            f'<div class="spotlight-title">{safe_text(target)} spotlight</div>'
            '<div class="spotlight-copy">'
            "This endpoint view links validation quality to operational review volume, so the portfolio shows both model performance and decision impact."
            "</div>"
            f'<div class="spotlight-grid">{"".join(metrics)}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if target_column in probability_columns:
        fig = px.histogram(
            predictions,
            x=target_column,
            nbins=24,
            color_discrete_sequence=[BRAND["teal"]],
            title=f"{target} predicted-risk distribution",
        )
        fig.add_vline(
            x=alert_threshold / 100,
            line_dash="dash",
            line_color=BRAND["red"],
            annotation_text=f"{alert_threshold}% review threshold",
            annotation_position="top right",
        )
        fig.update_layout(bargap=0.08)
        st.plotly_chart(fig_style(fig, height=330), width="stretch", config=CHART_CONFIG)


def sidebar_paths() -> tuple[dict[str, Path], str, int, str, Any]:
    st.sidebar.markdown(
        (
            '<div class="sidebar-hero-card">'
            '<div class="sidebar-eyebrow">Clinical AI Portfolio</div>'
            '<div class="sidebar-title">ED Deterioration Command Center</div>'
            '<div class="sidebar-copy">'
            "Validated multimodal risk modeling with ECG, labs, vitals, calibration, "
            "decision curves, and explainability."
            "</div></div>"
        ),
        unsafe_allow_html=True,
    )
    impact_lens = st.sidebar.selectbox(
        "Impact lens",
        ["ED triage", "ICU capacity", "Safety review"],
        help="Changes the real-world impact narrative shown in this control panel.",
    )
    workflow_focus = st.sidebar.selectbox(
        "Workflow focus",
        ["Data Gate", "Model", "Validation", "Calibration", "Utility"],
        index=2,
        help="Animates and highlights the selected stage in the dashboard workflow.",
    )
    alert_threshold = st.sidebar.slider(
        "Risk review threshold",
        min_value=5,
        max_value=80,
        value=30,
        step=5,
        format="%d%%",
        help="Counts how many patient samples cross this maximum predicted-risk threshold.",
    )
    insights_slot = st.sidebar.container()
    run_source = st.sidebar.selectbox(
        "Run source",
        ["Validated advanced demo", "Custom artifact paths"],
        help="Use the tracked synthetic demo outputs or point the dashboard at another completed local run.",
    )
    demo_artifact_dir = Path("demo_artifacts/advanced_smoke/evaluation_test")
    local_artifact_dir = Path("artifacts/advanced_smoke/evaluation_test")
    default_artifact = (
        str(demo_artifact_dir if demo_artifact_dir.exists() else local_artifact_dir)
        if run_source == "Validated advanced demo"
        else str(local_artifact_dir)
    )
    with st.sidebar.expander("Artifact sources", expanded=False):
        artifact_dir = Path(
            st.text_input("Evaluation directory", default_artifact)
        )
        default_explain_dir = artifact_dir.parent / artifact_dir.name.replace("evaluation_", "explain_")
        explain_dir = Path(st.text_input("Explainability directory", str(default_explain_dir)))
        preflight_dir = Path(
            st.text_input("Preflight directory", str(artifact_dir.parent / "preflight"))
        )
        calibration_dir = Path(
            st.text_input("Calibration directory", str(artifact_dir.parent / "calibration_test"))
        )
        decision_curve_dir = Path(
            st.text_input(
                "Decision curve directory",
                str(artifact_dir.parent / "decision_curve_test"),
            )
        )
    st.sidebar.caption("Local artifacts are ignored by Git to protect health data.")
    paths = {
        "artifact": artifact_dir,
        "explain": explain_dir,
        "preflight": preflight_dir,
        "calibration": calibration_dir,
        "decision_curve": decision_curve_dir,
    }
    return paths, impact_lens, alert_threshold, workflow_focus, insights_slot


def sidebar_metric(label: str, value: str, caption: str) -> str:
    return (
        '<div class="sidebar-metric">'
        f"<span>{safe_text(label)}</span>"
        f"<strong>{safe_text(value)}</strong>"
        f"<small>{safe_text(caption)}</small>"
        "</div>"
    )


def impact_copy(impact_lens: str, top_target: str) -> tuple[str, str]:
    if impact_lens == "ICU capacity":
        return (
            "Capacity planning signal",
            f"Surfaces high-risk patients for ICU watchlist review, with {top_target} highlighted as the strongest validated endpoint in this run.",
        )
    if impact_lens == "Safety review":
        return (
            "Quality and safety signal",
            "Connects deterioration predictions to calibrated thresholds, decision-curve utility, and explanation artifacts for audit-ready model review.",
        )
    return (
        "Triage acceleration signal",
        "Prioritizes ECG plus EHR risk signals so ED teams can review patients most likely to deteriorate before escalation is obvious.",
    )


def render_sidebar_insights(
    availability: dict[str, bool],
    summary: dict[str, Any],
    by_target: pd.DataFrame | None,
    predictions: pd.DataFrame | None,
    preflight: dict[str, Any] | None,
    calibration: dict[str, Any] | None,
    utility: pd.DataFrame | None,
    impact_lens: str,
    alert_threshold: int,
) -> None:
    ready_count = sum(1 for value in availability.values() if value)
    total_count = len(availability)
    progress = 100 * ready_count / total_count if total_count else 0
    st.markdown('<div class="sidebar-section-label">Run health</div>', unsafe_allow_html=True)
    st.markdown(
        (
            '<div class="sidebar-progress-card">'
            '<div class="sidebar-progress-top">'
            '<span class="sidebar-progress-title">Validated artifacts</span>'
            f'<span class="sidebar-progress-score">{ready_count}/{total_count}</span>'
            "</div>"
            '<div class="sidebar-progress-track">'
            f'<div class="sidebar-progress-fill" style="width:{progress:.1f}%;"></div>'
            "</div></div>"
        ),
        unsafe_allow_html=True,
    )
    target_count = len(by_target) if by_target is not None else 0
    rows = preflight.get("dataset", {}).get("rows") if preflight else (len(predictions) if predictions is not None else "n/a")
    issue_count = len(preflight.get("issues", [])) if preflight else "n/a"
    useful_targets = (
        int((utility["useful_threshold_count"] > 0).sum()) if utility is not None and not utility.empty else 0
    )
    st.markdown(
        '<div class="sidebar-metric-grid">'
        + sidebar_metric("AUROC", fmt(summary.get("macro_auroc")), "macro validation")
        + sidebar_metric("AUPRC", fmt(summary.get("macro_average_precision")), "rare-event signal")
        + sidebar_metric("Targets", str(target_count), "deterioration labels")
        + sidebar_metric("Rows", str(rows), "records checked")
        + "</div>",
        unsafe_allow_html=True,
    )

    top_target = "loaded endpoint"
    top_caption = "validation artifact pending"
    if by_target is not None and not by_target.empty:
        best = by_target.sort_values("average_precision", ascending=False).iloc[0]
        top_target = compact_target(best["target"], 24)
        top_caption = f"AUPRC {fmt(best['average_precision'])}"
    alert_count = "n/a"
    alert_caption = "predictions pending"
    if predictions is not None:
        risk_cols, _ = get_probability_columns(predictions)
        if risk_cols:
            peak_risk = predictions[risk_cols].max(axis=1)
            alert_count = str(int((peak_risk >= alert_threshold / 100).sum()))
            alert_caption = f"of {len(predictions)} samples at {alert_threshold}%"
    impact_title, impact_body = impact_copy(impact_lens, top_target)
    st.markdown('<div class="sidebar-section-label">Validated impact</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-metric-grid">'
        + sidebar_metric("Top endpoint", top_target, top_caption)
        + sidebar_metric("Review queue", alert_count, alert_caption)
        + sidebar_metric("Utility", str(useful_targets), "targets with net benefit")
        + sidebar_metric("Issues", str(issue_count), "preflight findings")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        (
            '<div class="sidebar-impact-card">'
            f"<strong>{safe_text(impact_title)}</strong>"
            f"<span>{safe_text(impact_body)}</span>"
            '<div class="sidebar-chip-row">'
            f'<span class="sidebar-chip">Preflight {safe_text(str(preflight.get("status", "missing")).upper() if preflight else "MISSING")}</span>'
            f'<span class="sidebar-chip">Brier {safe_text(fmt(calibration.get("test_macro_calibrated_brier")) if calibration else "n/a")}</span>'
            f'<span class="sidebar-chip">{safe_text(str(useful_targets))} useful endpoints</span>'
            "</div></div>"
        ),
        unsafe_allow_html=True,
    )


def workflow_step_html(label: str, caption: str, workflow_focus: str) -> str:
    klass = "workflow-step active" if label == workflow_focus else "workflow-step"
    return f'<div class="{klass}"><strong>{safe_text(label)}</strong><span>{safe_text(caption)}</span></div>'


def render_hero(paths: dict[str, Path], availability: dict[str, bool], workflow_focus: str) -> None:
    ready_count = sum(1 for value in availability.values() if value)
    pills = "".join(
        [
            status_pill("Evaluation", availability["evaluation"]),
            status_pill("Preflight", availability["preflight"]),
            status_pill("Calibration", availability["calibration"]),
            status_pill("Utility", availability["decision_curve"]),
            status_pill("Explainability", availability["explainability"]),
        ]
    )
    workflow = "".join(
        [
            workflow_step_html("Data Gate", "folds, labels, ECG readiness", workflow_focus),
            workflow_step_html("Model", "multimodal transformer", workflow_focus),
            workflow_step_html("Validation", "AUROC, AUPRC, Brier, ECE", workflow_focus),
            workflow_step_html("Calibration", "risk and thresholds", workflow_focus),
            workflow_step_html("Utility", "net benefit curves", workflow_focus),
        ]
    )
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-layout">
                <div>
                    <div class="hero-kicker">Validated Clinical ML Portfolio System</div>
                    <h1 class="hero-title">Multimodal Emergency Deterioration Intelligence</h1>
                    <p class="hero-subtitle">
                        A research-grade dashboard for evaluating ED deterioration risk with ECG waveform
                        modeling, tabular clinical signals, calibration, operating thresholds, decision curves,
                        subgroup checks, and explanation artifacts.
                    </p>
                    <div class="artifact-row">{pills}</div>
                    <div class="workflow">
                        {workflow}
                    </div>
                </div>
                <div class="hero-aside">
                    <div class="aside-label">Artifact Integrity</div>
                    <div class="aside-score">{ready_count}/5</div>
                    <div class="aside-caption">validated outputs connected to this run</div>
                    <div class="signal-grid">
                        <div class="signal-card"><strong>15 endpoints</strong><span>multi-label risk modeling</span></div>
                        <div class="signal-card"><strong>ECG + EHR</strong><span>waveforms, vitals, labs</span></div>
                        <div class="signal-card"><strong>Post-hoc risk</strong><span>calibration and thresholds</span></div>
                        <div class="signal-card"><strong>Clinical utility</strong><span>net benefit analysis</span></div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Evaluation source: `{paths['artifact']}`")


def render_workflow_focus(
    workflow_focus: str,
    summary: dict[str, Any],
    by_target: pd.DataFrame | None,
    preflight: dict[str, Any] | None,
    calibration: dict[str, Any] | None,
    utility: pd.DataFrame | None,
) -> None:
    target_count = len(by_target) if by_target is not None else 0
    rows = preflight.get("dataset", {}).get("rows", "n/a") if preflight else "n/a"
    issue_count = len(preflight.get("issues", [])) if preflight else "n/a"
    useful_targets = (
        int((utility["useful_threshold_count"] > 0).sum()) if utility is not None and not utility.empty else 0
    )
    stage_payload = {
        "Data Gate": (
            "Data Gate Integrity",
            "Validates split integrity, label availability, feature coverage, and ECG readiness before model results are trusted.",
            [("Status", str(preflight.get("status", "missing")).upper() if preflight else "Missing"), ("Rows", str(rows))],
            "preflight verified",
        ),
        "Model": (
            "Multimodal Model Signal",
            "Combines waveform-derived ECG representation with structured EHR signals for multi-label deterioration prediction.",
            [("Targets", str(target_count)), ("Inputs", "ECG + EHR")],
            "feature fusion",
        ),
        "Validation": (
            "Validation Performance",
            "Ranks deterioration risk across endpoints with discrimination, rare-event sensitivity, calibration loss, and reliability error.",
            [("AUROC", fmt(summary.get("macro_auroc"))), ("AUPRC", fmt(summary.get("macro_average_precision")))],
            "validated metrics",
        ),
        "Calibration": (
            "Calibrated Risk Layer",
            "Converts model scores into threshold-ready risk estimates with Brier score, ECE, and clinical operating points.",
            [
                ("Brier", fmt(calibration.get("test_macro_calibrated_brier")) if calibration else "n/a"),
                ("ECE", fmt(calibration.get("test_macro_calibrated_ece")) if calibration else "n/a"),
            ],
            "risk calibration",
        ),
        "Utility": (
            "Clinical Utility Evidence",
            "Uses decision-curve analysis to show where the model can add net benefit versus treat-all or treat-none policies.",
            [("Useful", str(useful_targets)), ("Issues", str(issue_count))],
            "net benefit",
        ),
    }
    title, copy, metrics, orbit_label = stage_payload[workflow_focus]
    metric_html = "".join(
        (
            '<div class="focus-metric">'
            f"<span>{safe_text(label)}</span>"
            f"<strong>{safe_text(value)}</strong>"
            "</div>"
        )
        for label, value in metrics
    )
    st.markdown(
        (
            '<div class="focus-panel">'
            "<div>"
            '<div class="focus-kicker">Interactive workflow focus</div>'
            f'<div class="focus-title">{safe_text(title)}</div>'
            f'<div class="focus-copy">{safe_text(copy)}</div>'
            "</div>"
            '<div class="focus-metrics">'
            f"{metric_html}"
            '<div class="focus-orbit">'
            f"<span>{safe_text(orbit_label)}</span>"
            "</div>"
            "</div>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_setup_message(paths: dict[str, Path]) -> None:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.error("Required evaluation artifacts were not found.")
    st.code(
        "python -m mdsed.synthetic_data --output data/smoke --n-samples 512 --signal-length 500\n"
        "python -m mdsed.preflight --config configs/advanced_smoke.yaml\n"
        "python -m mdsed.train --config configs/advanced_smoke.yaml\n"
        "python -m mdsed.evaluate --config configs/advanced_smoke.yaml "
        "--checkpoint artifacts/advanced_smoke/best_model.pt --split val\n"
        "python -m mdsed.evaluate --config configs/advanced_smoke.yaml "
        "--checkpoint artifacts/advanced_smoke/best_model.pt\n"
        "python -m mdsed.calibration --val-dir artifacts/advanced_smoke/evaluation_val "
        "--test-dir artifacts/advanced_smoke/evaluation_test "
        "--output-dir artifacts/advanced_smoke/calibration_test\n"
        "python -m mdsed.decision_curve --predictions "
        "artifacts/advanced_smoke/calibration_test/test_calibrated_predictions.csv "
        "--output-dir artifacts/advanced_smoke/decision_curve_test"
    )
    st.write("Current evaluation directory:", paths["artifact"])
    st.markdown("</div>", unsafe_allow_html=True)


def validation_bar_chart(by_target: pd.DataFrame, metric: str) -> go.Figure:
    plot_df = by_target.sort_values(metric, ascending=False).copy()
    fig = px.bar(
        plot_df,
        x=metric,
        y="target",
        orientation="h",
        color=metric,
        color_continuous_scale=["#b42318", "#b7791f", "#0f766e"],
        hover_data=["n", "prevalence"],
        title=f"Target-level {metric}",
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(autorange="reversed")
    return fig_style(fig, height=560)


def validation_scatter(by_target: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        by_target,
        x="prevalence",
        y="auroc",
        size="n",
        color="average_precision",
        color_continuous_scale=["#b42318", "#b7791f", "#0f766e"],
        hover_name="target",
        hover_data=["brier", "ece"],
        title="Discrimination by Target Prevalence",
    )
    fig.update_layout(coloraxis_colorbar_title="AUPRC")
    return fig_style(fig, height=440)


def render_overview(
    summary: dict[str, Any],
    by_target: pd.DataFrame,
    predictions: pd.DataFrame,
    preflight: dict[str, Any] | None,
    calibration: dict[str, Any] | None,
    utility: pd.DataFrame | None,
) -> None:
    rows = preflight.get("dataset", {}).get("rows") if preflight else len(predictions)
    useful_targets = (
        int((utility["useful_threshold_count"] > 0).sum()) if utility is not None and not utility.empty else 0
    )
    calibration_caption = "calibrated risk quality" if calibration else "calibration not loaded"
    st.markdown(evidence_strip(by_target, predictions, calibration, utility), unsafe_allow_html=True)
    kpis = [
        kpi_card("Macro AUROC", fmt(summary.get("macro_auroc")), "rank discrimination", BRAND["blue"]),
        kpi_card("Macro AUPRC", fmt(summary.get("macro_average_precision")), "rare event sensitivity", BRAND["teal"]),
        kpi_card("Macro Brier", fmt(summary.get("macro_brier")), calibration_caption, BRAND["amber"]),
        kpi_card("Useful Targets", str(useful_targets), "decision curve net benefit", BRAND["green"]),
    ]
    st.markdown(f'<div class="kpi-grid">{"".join(kpis)}</div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        section_title("Validation Snapshot")
        st.plotly_chart(validation_scatter(by_target), width="stretch", config=CHART_CONFIG)
    with right:
        section_title("Run Readiness")
        status_rows = pd.DataFrame(
            [
                {"artifact": "rows", "value": str(rows)},
                {"artifact": "targets", "value": str(len(by_target))},
                {"artifact": "predictions", "value": str(len(predictions))},
                {"artifact": "preflight_status", "value": str(preflight.get("status", "missing") if preflight else "missing")},
                {
                    "artifact": "calibrated_brier",
                    "value": fmt(calibration.get("test_macro_calibrated_brier")) if calibration else "missing",
                },
                {"artifact": "useful_targets", "value": str(useful_targets)},
            ]
        )
        st.dataframe(status_rows, width="stretch", hide_index=True)


def render_data_readiness(preflight: dict[str, Any] | None) -> None:
    if not preflight:
        st.info("No preflight report found.")
        return
    kpis = [
        kpi_card("Status", str(preflight.get("status", "unknown")).upper(), "data gate result", BRAND["green"]),
        kpi_card("Rows", str(preflight.get("dataset", {}).get("rows", "n/a")), "records checked", BRAND["blue"]),
        kpi_card("Targets", str(preflight.get("targets", {}).get("target_count", "n/a")), "deterioration labels", BRAND["teal"]),
        kpi_card("Issues", str(len(preflight.get("issues", []))), "errors and warnings", BRAND["red"]),
    ]
    st.markdown(f'<div class="kpi-grid">{"".join(kpis)}</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        section_title("Split Integrity")
        splits = pd.DataFrame(
            [
                {
                    "split": split,
                    "rows": details.get("rows"),
                    "observed_folds": str(details.get("observed_folds")),
                }
                for split, details in preflight.get("splits", {}).items()
            ]
        )
        st.dataframe(splits, width="stretch", hide_index=True)
    with right:
        section_title("Feature Coverage")
        features = preflight.get("features", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {"group": group, "count": count}
                    for group, count in features.get("by_prefix", {}).items()
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    if preflight.get("issues"):
        section_title("Preflight Issues")
        st.dataframe(pd.DataFrame(preflight["issues"]), width="stretch", hide_index=True)


def render_validation(by_target: pd.DataFrame, predictions: pd.DataFrame, alert_threshold: int) -> None:
    target_options = by_target.sort_values("average_precision", ascending=False)["target"].tolist()
    selected_target = st.selectbox(
        "Target spotlight",
        target_options,
        help="Choose an endpoint to connect validation metrics with risk-review workload.",
    )
    selected_row = by_target.loc[by_target["target"] == selected_target].iloc[0]
    render_target_spotlight(selected_row, predictions, alert_threshold)
    metric_options = [column for column in ["auroc", "average_precision", "brier", "ece"] if column in by_target]
    metric = st.segmented_control("Metric", metric_options, default=metric_options[0])
    st.plotly_chart(validation_bar_chart(by_target, metric), width="stretch", config=CHART_CONFIG)
    section_title("Target Metrics")
    st.dataframe(
        by_target.sort_values(metric, ascending=False),
        width="stretch",
        hide_index=True,
    )


def render_patient_risk(predictions: pd.DataFrame, alert_threshold: int) -> None:
    probability_columns, prefix = get_probability_columns(predictions)
    source = "calibrated" if prefix == "calibrated_prob_" else "raw"
    sample_index = st.slider("Patient sample", 0, len(predictions) - 1, 0)
    sample = predictions.iloc[sample_index]
    risk = (
        pd.DataFrame(
            {
                "target": [column.removeprefix(prefix) for column in probability_columns],
                "risk": [sample[column] for column in probability_columns],
            }
        )
        .sort_values("risk", ascending=False)
        .reset_index(drop=True)
    )
    top_risk = risk.iloc[0]
    review_count = int((risk["risk"] >= alert_threshold / 100).sum())
    action_band = "Immediate review" if float(top_risk["risk"]) >= alert_threshold / 100 else "Watchlist"
    st.markdown(
        (
            '<div class="spotlight-panel">'
            f'<div class="spotlight-title">Sample {sample_index} action summary</div>'
            '<div class="spotlight-copy">'
            "The selected threshold turns probability scores into a review queue, making the dashboard feel like an operational decision tool."
            "</div>"
            '<div class="spotlight-grid">'
            + spotlight_metric("Action band", action_band)
            + spotlight_metric("Top risk", str(top_risk["target"]))
            + spotlight_metric("Peak score", pct(top_risk["risk"]))
            + spotlight_metric("Above threshold", str(review_count))
            + spotlight_metric("Source", source.title())
            + "</div></div>"
        ),
        unsafe_allow_html=True,
    )
    left, right = st.columns([0.82, 1.18], gap="large")
    with left:
        section_title(f"Top {source.title()} Risks")
        st.markdown(risk_rows(risk), unsafe_allow_html=True)
    with right:
        fig = px.bar(
            risk.head(12),
            x="risk",
            y="target",
            orientation="h",
            color="risk",
            color_continuous_scale=["#0f766e", "#b7791f", "#b42318"],
            title=f"Sample {sample_index} risk profile",
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(
            x=alert_threshold / 100,
            line_dash="dash",
            line_color=BRAND["red"],
            annotation_text=f"{alert_threshold}% review",
            annotation_position="top right",
        )
        st.plotly_chart(fig_style(fig, height=500), width="stretch", config=CHART_CONFIG)
    st.dataframe(risk, width="stretch", hide_index=True)


def render_calibration_and_utility(
    calibration: dict[str, Any] | None,
    calibration_dir: Path,
    utility: pd.DataFrame | None,
    decision_curve_dir: Path,
) -> None:
    if calibration:
        kpis = [
            kpi_card("Raw Brier", fmt(calibration.get("test_macro_raw_brier")), "test split", BRAND["amber"]),
            kpi_card(
                "Calibrated Brier",
                fmt(calibration.get("test_macro_calibrated_brier")),
                "post-hoc risk",
                BRAND["teal"],
            ),
            kpi_card("Raw ECE", fmt(calibration.get("test_macro_raw_ece")), "calibration error", BRAND["violet"]),
            kpi_card(
                "Calibrated ECE",
                fmt(calibration.get("test_macro_calibrated_ece")),
                "calibration error",
                BRAND["green"],
            ),
        ]
        st.markdown(f'<div class="kpi-grid">{"".join(kpis)}</div>', unsafe_allow_html=True)
    else:
        st.info("No calibration summary found.")

    left, right = st.columns(2, gap="large")
    with left:
        thresholds = load_csv(str(calibration_dir / "test_operating_points.csv"))
        if thresholds is not None:
            section_title("Clinical Operating Points")
            display_cols = ["target", "operating_point", "threshold", "sensitivity", "specificity", "ppv", "npv"]
            st.dataframe(
                thresholds[display_cols].sort_values(["target", "operating_point"]).head(120),
                width="stretch",
                hide_index=True,
            )
    with right:
        reliability = load_csv(str(calibration_dir / "reliability_bins.csv"))
        if reliability is not None:
            aggregate = (
                reliability.groupby(["split", "probability_type", "bin"], as_index=False)
                .agg(mean_probability=("mean_probability", "mean"), observed_rate=("observed_rate", "mean"))
                .dropna()
            )
            fig = px.line(
                aggregate,
                x="mean_probability",
                y="observed_rate",
                color="probability_type",
                line_dash="split",
                markers=True,
                title="Reliability Curve",
            )
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(color="#14213d", dash="dash"),
                    name="ideal",
                )
            )
            st.plotly_chart(fig_style(fig, height=430), width="stretch", config=CHART_CONFIG)

    if utility is not None and not utility.empty:
        section_title("Decision Curve Clinical Utility")
        st.dataframe(utility.head(15), width="stretch", hide_index=True)
        macro_curve = load_csv(str(decision_curve_dir / "decision_curve_macro.csv"))
        if macro_curve is not None:
            fig = px.line(
                macro_curve,
                x="threshold",
                y="net_benefit",
                color="strategy",
                title="Macro Net Benefit",
            )
            st.plotly_chart(fig_style(fig, height=430), width="stretch", config=CHART_CONFIG)


def render_explainability(explain_dir: Path) -> None:
    tabular_importance = load_csv(str(explain_dir / "tabular_permutation_importance.csv"))
    lead_importance = load_csv(str(explain_dir / "ecg_lead_occlusion_importance.csv"))
    if tabular_importance is None and lead_importance is None:
        st.info("No explainability artifacts found.")
        return
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        if tabular_importance is not None:
            top_tabular = tabular_importance.sort_values("importance", ascending=False).head(18)
            fig = px.bar(
                top_tabular,
                x="importance",
                y="feature",
                orientation="h",
                color="importance",
                color_continuous_scale=["#b42318", "#b7791f", "#0f766e"],
                title="Tabular Permutation Importance",
            )
            fig.update_layout(coloraxis_showscale=False)
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_style(fig, height=540), width="stretch", config=CHART_CONFIG)
    with right:
        if lead_importance is not None:
            fig = px.bar(
                lead_importance.sort_values("importance", ascending=False),
                x="lead",
                y="importance",
                color="importance",
                color_continuous_scale=["#b42318", "#b7791f", "#0f766e"],
                title="ECG Lead Occlusion",
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_style(fig, height=430), width="stretch", config=CHART_CONFIG)
            st.dataframe(lead_importance, width="stretch", hide_index=True)


init_visual_state()
visual_theme = st.sidebar.segmented_control(
    "Visual theme",
    ["Light", "Dark"],
    key="visual_theme_choice",
    help="Light forces a bright canvas; Dark forces a dark command-center canvas.",
)
motion_mode = st.sidebar.segmented_control(
    "Motion",
    ["Calm", "Immersive"],
    key="motion_mode",
    help="Controls glow intensity and animation timing.",
)
inject_css(visual_theme, motion_mode)
paths, impact_lens, alert_threshold, workflow_focus, sidebar_insights_slot = sidebar_paths()

metrics_path = paths["artifact"] / "metrics_summary.json"
by_target_path = paths["artifact"] / "metrics_by_target.csv"
predictions_path = paths["artifact"] / "predictions.csv"
preflight_path = paths["preflight"] / "preflight_report.json"
calibration_summary_path = paths["calibration"] / "calibration_summary.json"
decision_curve_summary_path = paths["decision_curve"] / "clinical_utility_summary.csv"
calibrated_predictions_path = paths["calibration"] / "test_calibrated_predictions.csv"

metrics = load_json(str(metrics_path))
by_target = load_csv(str(by_target_path))
predictions = load_csv(str(calibrated_predictions_path))
if predictions is None:
    predictions = load_csv(str(predictions_path))
preflight = load_json(str(preflight_path))
calibration = load_json(str(calibration_summary_path))
utility = load_csv(str(decision_curve_summary_path))

availability = {
    "evaluation": metrics is not None and by_target is not None and predictions is not None,
    "preflight": preflight is not None,
    "calibration": calibration is not None,
    "decision_curve": utility is not None,
    "explainability": (paths["explain"] / "tabular_permutation_importance.csv").exists()
    or (paths["explain"] / "ecg_lead_occlusion_importance.csv").exists(),
}

summary = metrics.get("summary", {}) if metrics else {}
with sidebar_insights_slot:
    render_sidebar_insights(
        availability,
        summary,
        by_target,
        predictions,
        preflight,
        calibration,
        utility,
        impact_lens,
        alert_threshold,
    )

render_hero(paths, availability, workflow_focus)
render_workflow_focus(workflow_focus, summary, by_target, preflight, calibration, utility)

if not availability["evaluation"]:
    render_setup_message(paths)
    st.stop()

overview_tab, readiness_tab, validation_tab, patient_tab, calibration_tab, explain_tab = st.tabs(
    [
        "Overview",
        "Data Readiness",
        "Validation",
        "Patient Risk",
        "Calibration and Utility",
        "Explainability",
    ]
)

with overview_tab:
    render_overview(summary, by_target, predictions, preflight, calibration, utility)

with readiness_tab:
    render_data_readiness(preflight)

with validation_tab:
    render_validation(by_target, predictions, alert_threshold)

with patient_tab:
    render_patient_risk(predictions, alert_threshold)

with calibration_tab:
    render_calibration_and_utility(calibration, paths["calibration"], utility, paths["decision_curve"])

with explain_tab:
    render_explainability(paths["explain"])

st.caption(
    "Research demonstration only. Not a clinical device, diagnosis system, or substitute for clinical judgment."
)
