import io
import json
import os
import random
import re
import threading
import time
import chardet
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import vk_api
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from vk_api.bot_longpoll import VkBotEventType, VkBotLongPoll

st.set_page_config(
    page_title="UniPulse — LoneTensor",
    page_icon="●",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Автономный фоновый воркер ВК-бота (Singleton) ---
GROUP_ID = 244147010

def _make_vk_keyboard():
    return json.dumps({
        "one_time": False,
        "buttons": [
            [
                {"action": {"type": "text", "label": "Как загрузить файл?"}, "color": "primary"},
                {"action": {"type": "text", "label": "Не открывается сайт"}, "color": "secondary"},
            ],
            [
                {"action": {"type": "text", "label": "Сообщить о проблеме"}, "color": "positive"},
                {"action": {"type": "text", "label": "О системе LoneTensor"}, "color": "secondary"},
            ],
        ],
    }, ensure_ascii=False)

def _vk_bot_loop(token: str):
    kb = _make_vk_keyboard()
    while True:
        try:
            vk_session = vk_api.VkApi(token=token)
            vk = vk_session.get_api()
            longpoll = VkBotLongPoll(vk_session, GROUP_ID)
            for event in longpoll.listen():
                if event.type == VkBotEventType.MESSAGE_NEW:
                    msg = event.obj.message
                    user_id = msg["from_id"]
                    text = msg.get("text", "").strip().lower()

                    if "загрузить" in text or "файл" in text:
                        reply = (
                            "В левом меню сайта UniPulse нажмите «Browse files» и выберите один или сразу несколько файлов "
                            "в формате CSV, Excel (.xlsx) или TXT. Кодировка и разделители определятся автоматически."
                        )
                    elif "не открывается" in text or "сайт" in text:
                        reply = (
                            "Актуальный адрес панели мониторинга: https://unipulsetensor.streamlit.app\n"
                            "Если страница заснула после простоя, подождите 15–20 секунд до пробуждения сервера."
                        )
                    elif "проблем" in text:
                        reply = (
                            "Опишите ситуацию одним сообщением (укажите корпус, аудиторию или суть сбоя). "
                            "Обращение будет обезличено по 152-ФЗ и передано в диспетчерский контур."
                        )
                    elif "lonetensor" in text or "системе" in text:
                        reply = (
                            "UniPulse × LoneTensor — система раннего выявления системных инцидентов ЧГУ: "
                            "автоматическая очистка ПДн, семантическая кластеризация жалоб и маршрутизация по службам."
                        )
                    else:
                        reply = (
                            "Доброго времени суток! 👋\n"
                            "Спасибо за обращение. Менеджер подключится к чату через пару минут — "
                            "пожалуйста, оставайтесь на связи!"
                        )

                    vk.messages.send(
                        user_id=user_id,
                        message=reply,
                        random_id=random.randint(1, 2_147_483_647),
                        keyboard=kb,
                    )
        except Exception:
            time.sleep(5)

@st.cache_resource
def start_vk_bot_background():
    token = ""
    try:
        token = st.secrets.get("VK_GROUP_TOKEN", "")
    except Exception:
        token = os.environ.get("VK_GROUP_TOKEN", "")

    if not token:
        return False

    t = threading.Thread(target=_vk_bot_loop, args=(token,), daemon=True)
    t.start()
    return True

vk_bot_active = start_vk_bot_background()

# --- Принудительная высококонтрастная тёмная тема ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-base: #09090B;
        --bg-surface: #121216;
        --bg-elevated: #1C1C22;
        --border-subtle: rgba(255, 255, 255, 0.14);
        --border-highlight: rgba(255, 255, 255, 0.24);
        --text-primary: #FAFAFA;
        --text-secondary: #D4D4D8;
        --text-muted: #A1A1AA;
        --accent: #2563EB;
        --ease-out-expo: cubic-bezier(0.16, 1, 0.3, 1);
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: var(--bg-base) !important;
        color: var(--text-primary) !important;
        -webkit-font-smoothing: antialiased;
    }

    .stApp p, .stApp span, .stApp label, .stApp div, .stApp h1, .stApp h2, .stApp h3 {
        color: var(--text-primary);
    }

    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        padding-top: 1.75rem !important;
        padding-bottom: 3rem !important;
        max-width: 1380px !important;
    }

    section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
        background-color: #0D0D11 !important;
        border-right: 1px solid var(--border-subtle) !important;
    }
    section[data-testid="stSidebar"] * {
        color: #E4E4E7 !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem !important;
    }

    [data-testid="stAlert"], [data-testid="stNotification"] {
        background-color: #181418 !important;
        border: 1px solid rgba(239, 68, 68, 0.45) !important;
        border-radius: 10px !important;
        color: #FCA5A5 !important;
    }
    [data-testid="stAlert"] * {
        color: #FCA5A5 !important;
    }

    [data-testid="stFileUploader"] section {
        background-color: #141419 !important;
        border: 1px dashed rgba(255, 255, 255, 0.28) !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #27272A !important;
        color: #FAFAFA !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
    }

    .up-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 500;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #A1A1AA !important;
        display: inline-flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 0.35rem;
    }
    .up-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #10B981;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
    }
    .up-h1 {
        font-size: 1.9rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        line-height: 1.2;
        color: #FAFAFA !important;
        margin: 0 0 0.35rem 0;
    }
    .up-subtitle {
        font-size: 0.94rem;
        color: #A1A1AA !important;
        margin: 0 0 1.5rem 0;
        line-height: 1.5;
    }

    .auth-shell {
        background: linear-gradient(180deg, #15151A 0%, #101014 100%);
        border: 1px solid var(--border-subtle);
        border-top: 1px solid var(--border-highlight);
        border-radius: 14px;
        padding: 28px;
        margin-bottom: 16px;
    }
    .auth-brand {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #93C5FD !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .auth-title {
        font-size: 1.55rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: #FAFAFA !important;
        margin-bottom: 6px;
    }
    .auth-desc {
        font-size: 0.88rem;
        color: #A1A1AA !important;
        line-height: 1.5;
    }

    [data-testid="stTextInput"] > div,
    [data-testid="stTextInput"] div[data-baseweb="input"],
    [data-testid="stTextInput"] div[data-baseweb="base-input"],
    [data-testid="stTextInput"] input,
    div[data-baseweb="select"] > div {
        background-color: #141419 !important;
        border-color: rgba(255, 255, 255, 0.22) !important;
        border-radius: 8px !important;
        color: #FAFAFA !important;
        -webkit-text-fill-color: #FAFAFA !important;
        caret-color: #FAFAFA !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        background-color: transparent !important;
        color: #FAFAFA !important;
        -webkit-text-fill-color: #FAFAFA !important;
    }
    [data-testid="stTextInput"] input::placeholder {
        color: #6B7280 !important;
        -webkit-text-fill-color: #6B7280 !important;
    }
    [data-testid="stTextInput"] button {
        background-color: #141419 !important;
        color: #A1A1AA !important;
    }
    ul[data-baseweb="menu"] {
        background-color: #18181D !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
    }
    ul[data-baseweb="menu"] li {
        color: #FAFAFA !important;
    }

    button[kind="primary"],
    button[kind="primaryFormSubmit"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover,
    button[kind="primaryFormSubmit"]:hover,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: #1D4ED8 !important;
    }
    button[kind="primary"] *,
    button[kind="primaryFormSubmit"] *,
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-primaryFormSubmit"] * {
        color: #FFFFFF !important;
    }

    button[kind="secondary"],
    button[kind="secondaryFormSubmit"],
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-secondaryFormSubmit"],
    a[data-testid="stBaseLinkButton-secondary"] {
        background-color: #1C1C22 !important;
        color: #FAFAFA !important;
        border: 1px solid rgba(255, 255, 255, 0.24) !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    button[kind="secondary"]:hover,
    button[kind="secondaryFormSubmit"]:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stBaseButton-secondaryFormSubmit"]:hover,
    a[data-testid="stBaseLinkButton-secondary"]:hover {
        background-color: #27272F !important;
        border-color: rgba(255, 255, 255, 0.4) !important;
    }
    button[kind="secondary"] *,
    button[kind="secondaryFormSubmit"] *,
    [data-testid="stBaseButton-secondary"] *,
    [data-testid="stBaseButton-secondaryFormSubmit"] *,
    a[data-testid="stBaseLinkButton-secondary"] * {
        color: #FAFAFA !important;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 22px;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .kpi-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-top: 1px solid var(--border-highlight);
        border-radius: 12px;
        padding: 18px 20px;
        transition: transform 0.25s var(--ease-out-expo), border-color 0.25s var(--ease-out-expo);
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(255, 255, 255, 0.28);
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 500;
        color: #D4D4D8 !important;
        margin-bottom: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-label span {
        color: #D4D4D8 !important;
    }
    .kpi-value {
        font-variant-numeric: tabular-nums;
        font-size: 2rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: #FFFFFF !important;
        line-height: 1.1;
    }
    .kpi-foot {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #A1A1AA !important;
        margin-top: 8px;
    }
    .pill-crit {
        background: rgba(239, 68, 68, 0.16);
        color: #FCA5A5 !important;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .pill-ok {
        background: rgba(16, 185, 129, 0.14);
        color: #6EE
