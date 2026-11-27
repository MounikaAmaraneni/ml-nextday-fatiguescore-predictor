"""Colours and CSS. Native widget colours come from .streamlit/config.toml; this file only
styles what Streamlit cannot: the sidebar, the hero and the result/tips cards."""

import streamlit as st

PURPLE = "#5B4BC4"
PURPLE_DARK = "#3B2F86"
PURPLE_SOFT = "#EEEBFB"
INK = "#1F1A3D"
MUTED = "#5E5A78"

CSS = f"""
<style>
.block-container {{ padding-top: 3rem; padding-bottom: 2rem; max-width: 1280px; }}

[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {PURPLE_DARK} 0%, #2A2160 100%); }}
[data-testid="stSidebar"] * {{ color: #ECEAFB; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 10px; padding: .55rem .8rem; }}
[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.10); }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{
    background: rgba(255,255,255,.20); font-weight: 600;
}}

:focus-visible {{ outline: 3px solid #A99CF2; outline-offset: 2px; }}

.hero {{
    background: linear-gradient(100deg, {PURPLE_SOFT} 0%, #F7F5FF 60%, #E7E2FB 100%);
    border: 1px solid #E2DDF7; border-radius: 18px; padding: 1.3rem 1.6rem; margin-bottom: 1.2rem;
}}
.hero h1 {{ font-size: 1.9rem; margin: 0; padding: 0; color: {INK}; }}
.hero p {{ margin: .3rem 0 0 0; color: {MUTED}; max-width: 60ch; }}

.card-title {{ font-size: 1.1rem; font-weight: 700; color: {INK}; margin-bottom: .1rem; }}
.card-sub {{ color: {MUTED}; font-size: .9rem; margin-bottom: .6rem; max-width: 70ch; }}

.result {{ border-radius: 14px; padding: 1.1rem 1.3rem; display: flex; gap: 1rem;
    align-items: center; flex-wrap: wrap; }}
.result .label {{ font-size: .85rem; color: {MUTED}; font-weight: 600; }}
.result .band {{ font-size: 1.9rem; font-weight: 800; line-height: 1.1; }}
.result .pill {{ margin-left: auto; background: rgba(255,255,255,.8); border-radius: 999px;
    padding: .3rem .8rem; font-size: .9rem; font-weight: 600; color: {INK}; white-space: nowrap; }}

.tips {{ background: {PURPLE_SOFT}; border-radius: 14px; padding: 1rem 1.2rem; margin-top: 1rem; }}
.tips h4 {{ margin: 0 0 .4rem 0; color: {PURPLE_DARK}; font-size: 1rem; }}
.tips ul {{ margin: 0; padding-left: 1.1rem; }}
.tips li {{ margin-bottom: .25rem; color: #2E2A4A; }}

.placeholder {{ text-align: center; padding: 3rem 1rem; color: {MUTED}; }}
.muted {{ color: {MUTED}; font-size: .85rem; }}

[data-testid="stMetricValue"] {{ color: {PURPLE_DARK}; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True
    )


def card_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{title}</div>{sub}', unsafe_allow_html=True)


def empty_state(message: str) -> None:
    st.markdown(f'<div class="placeholder">{message}</div>', unsafe_allow_html=True)
