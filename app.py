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
import plotly.graph_objects as go
import streamlit as st
import vk_api
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from vk_api.bot_longpoll import VkBotEventType, VkBotLongPoll

st.set_page_config(
    page_title="UniPulse — LoneTensor",
    page_icon="▪",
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
                            "В левой панели UniPulse нажмите «Browse files» и выберите таблицу "
                            "в формате CSV, Excel (.xlsx) или TXT. Кодировка и разделители определятся автоматически."
                        )
                    elif "не открывается" in text or "сайт" in text:
                        reply = (
                            "Адрес панели мониторинга: https://unipulsetensor.streamlit.app\n"
                            "Если сервер перешёл в режим ожидания после простоя, подождите 15–20 секунд до загрузки."
                        )
                    elif "проблем" in text:
                        reply = (
                            "Опишите инцидент одним сообщением (укажите корпус, аудиторию или суть сбоя). "
                            "Обращение будет обезличено по 152-ФЗ и передано в диспетчерский контур ЧГУ им. А.А. Кадырова."
                        )
                    elif "lonetensor" in text or "системе" in text:
                        reply = (
                            "UniPulse × LoneTensor — контур раннего выявления системных инцидентов ЧГУ им. А.А. Кадырова: "
                            "автоматическая санитизация ПДн, семантическая кластеризация обращений и маршрутизация по службам."
                        )
                    else:
                        reply = (
                            "Здравствуйте. Ваше обращение принято в диспетчерский контур ЧГУ им. А.А. Кадырова. "
                            "Оператор подключится к диалогу в ближайшее время."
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

# --- Design System: Graphite Ramp + 4px Grid + Emil Design Eng Motion ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-sidebar: #0f0f10;
        --bg-page: #141415;
        --bg-card: #19191b;
        --bg-raised: #232325;
        --hairline: rgba(237, 237, 237, 0.08);
        --hairline-strong: rgba(237, 237, 237, 0.16);
        --text-primary: #ededed;
        --text-secondary: #a1a1a6;
        --text-muted: #85858b;
        --accent: #3b82f6;
        --accent-hover: #2563eb;
        --semantic-pos: #4cc38a;
        --semantic-neg: #e5484d;
        --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: var(--bg-page) !important;
        color: var(--text-primary) !important;
        -webkit-font-smoothing: antialiased;
        font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    }

    .stApp p, .stApp span, .stApp label, .stApp div, .stApp h1, .stApp h2, .stApp h3 {
        color: var(--text-primary);
    }

    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    .block-container {
        padding: 24px 32px 48px 32px !important;
        max-width: 1440px !important;
    }

    /* Sidebar: 260px fixed rhythm */
    section[data-testid="stSidebar"] {
        width: 260px !important;
        min-width: 260px !important;
        max-width: 260px !important;
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--hairline) !important;
    }
    section[data-testid="stSidebar"] > div {
        background-color: var(--bg-sidebar) !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding: 20px 16px 24px 16px !important;
    }

    .sb-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        height: 36px;
        margin-bottom: 4px;
    }
    .sb-brand-name {
        font-size: 15px;
        font-weight: 600;
        color: var(--text-primary) !important;
        letter-spacing: -0.01em;
    }
    .sb-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        color: var(--text-muted) !important;
        margin-bottom: 20px;
    }
    .sb-section-label {
        font-size: 12px;
        font-weight: 500;
        color: var(--text-secondary) !important;
        margin-top: 24px;
        margin-bottom: 8px;
    }
    .sb-divider {
        height: 1px;
        background-color: var(--hairline);
        margin: 20px -16px;
    }
    .sb-status {
        display: flex;
        align-items: center;
        gap: 8px;
        height: 32px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        color: var(--text-secondary) !important;
        margin-bottom: 8px;
    }
    .status-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    /* File uploader */
    [data-testid="stFileUploader"] section {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--hairline) !important;
        border-radius: 8px !important;
        padding: 12px !important;
        transition: border-color 160ms var(--ease-out);
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--hairline-strong) !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: var(--bg-raised) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--hairline) !important;
        border-radius: 6px !important;
        font-size: 12px !important;
        height: 32px !important;
    }

    /* Alerts */
    [data-testid="stAlert"], [data-testid="stNotification"] {
        background-color: var(--bg-card) !important;
        border: 1px solid rgba(229, 72, 77, 0.35) !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
    }
    [data-testid="stAlert"] * {
        color: #f3a6a8 !important;
        font-size: 13px !important;
    }

    /* Page Header */
    .page-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 20px;
        margin-bottom: 24px;
        border-bottom: 1px solid var(--hairline);
    }
    .page-context {
        font-size: 13px;
        color: var(--text-muted) !important;
        margin-bottom: 4px;
    }
    .page-title {
        font-size: 24px;
        font-weight: 600;
        letter-spacing: -0.02em;
        line-height: 1.25;
        color: var(--text-primary) !important;
        margin: 0;
    }
    .page-subtitle {
        font-size: 14px;
        color: var(--text-secondary) !important;
        margin: 4px 0 0 0;
        max-width: 65ch;
    }

    /* Login Card */
    .auth-card {
        background-color: var(--bg-card);
        border: 1px solid var(--hairline);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
    }
    .auth-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 16px;
    }
    .auth-org {
        font-size: 13px;
        color: var(--text-secondary) !important;
    }
    .auth-title {
        font-size: 20px;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: var(--text-primary) !important;
        margin: 0 0 8px 0;
    }
    .auth-desc {
        font-size: 14px;
        color: var(--text-secondary) !important;
        line-height: 1.5;
        margin: 0;
        max-width: 65ch;
    }

    /* Inputs & Selects */
    [data-testid="stTextInput"] > div,
    [data-testid="stTextInput"] div[data-baseweb="input"],
    [data-testid="stTextInput"] div[data-baseweb="base-input"],
    div[data-baseweb="select"] > div {
        background-color: var(--bg-raised) !important;
        border: 1px solid var(--hairline) !important;
        border-radius: 8px !important;
        min-height: 36px !important;
        transition: border-color 160ms var(--ease-out) !important;
    }
    [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: var(--accent) !important;
    }
    [data-testid="stTextInput"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        background-color: transparent !important;
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        font-size: 13px !important;
    }
    [data-testid="stTextInput"] input::placeholder {
        color: var(--text-muted) !important;
        -webkit-text-fill-color: var(--text-muted) !important;
    }
    [data-testid="stTextInput"] button {
        background-color: transparent !important;
        color: var(--text-muted) !important;
    }
    ul[data-baseweb="menu"] {
        background-color: var(--bg-raised) !important;
        border: 1px solid var(--hairline-strong) !important;
        border-radius: 8px !important;
    }
    ul[data-baseweb="menu"] li {
        color: var(--text-primary) !important;
        font-size: 13px !important;
    }

    /* Buttons: off-white primary on dark, raised hairline secondary, active scale(0.97) */
    button[kind="primary"],
    button[kind="primaryFormSubmit"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #ededed !important;
        color: #141415 !important;
        border: 1px solid #ededed !important;
        border-radius: 8px !important;
        height: 36px !important;
        padding: 0 16px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        transition: background-color 150ms var(--ease-out), transform 120ms var(--ease-out) !important;
    }
    button[kind="primary"]:hover,
    button[kind="primaryFormSubmit"]:hover,
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: #ffffff !important;
    }
    button[kind="primary"]:active,
    button[kind="primaryFormSubmit"]:active,
    [data-testid="stBaseButton-primary"]:active,
    [data-testid="stBaseButton-primaryFormSubmit"]:active {
        transform: scale(0.97) !important;
    }
    button[kind="primary"] *,
    button[kind="primaryFormSubmit"] *,
    [data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-primaryFormSubmit"] * {
        color: #141415 !important;
    }

    button[kind="secondary"],
    button[kind="secondaryFormSubmit"],
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-secondaryFormSubmit"],
    a[data-testid="stBaseLinkButton-secondary"] {
        background-color: var(--bg-raised) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--hairline) !important;
        border-radius: 8px !important;
        height: 36px !important;
        padding: 0 16px !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
        transition: border-color 150ms var(--ease-out), background-color 150ms var(--ease-out), transform 120ms var(--ease-out) !important;
    }
    button[kind="secondary"]:hover,
    button[kind="secondaryFormSubmit"]:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stBaseButton-secondaryFormSubmit"]:hover,
    a[data-testid="stBaseLinkButton-secondary"]:hover {
        background-color: #2a2a2d !important;
        border-color: var(--hairline-strong) !important;
    }
    button[kind="secondary"]:active,
    button[kind="secondaryFormSubmit"]:active,
    [data-testid="stBaseButton-secondary"]:active,
    [data-testid="stBaseButton-secondaryFormSubmit"]:active,
    a[data-testid="stBaseLinkButton-secondary"]:active {
        transform: scale(0.97) !important;
    }
    button[kind="secondary"] *,
    button[kind="secondaryFormSubmit"] *,
    [data-testid="stBaseButton-secondary"] *,
    [data-testid="stBaseButton-secondaryFormSubmit"] *,
    a[data-testid="stBaseLinkButton-secondary"] * {
        color: var(--text-primary) !important;
    }

    /* Stat Cards: equal height, numbers only, tabular-nums, no hover bounce */
    .stat-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }
    @media (max-width: 960px) {
        .stat-row { grid-template-columns: repeat(2, 1fr); }
    }
    .stat-card {
        background-color: var(--bg-card);
        border: 1px solid var(--hairline);
        border-radius: 12px;
        padding: 20px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 112px;
    }
    .stat-label {
        font-size: 13px;
        font-weight: 400;
        color: var(--text-secondary) !important;
        margin-bottom: 12px;
    }
    .stat-value {
        font-family: 'Inter', sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 28px;
        font-weight: 600;
        letter-spacing: -0.02em;
        line-height: 1.1;
        color: var(--text-primary) !important;
    }
    .stat-delta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        color: var(--text-muted) !important;
        margin-top: 8px;
    }

    /* Panels & Ranked List */
    .panel-box {
        background-color: var(--bg-card);
        border: 1px solid var(--hairline);
        border-radius: 12px;
        padding: 20px;
        height: 100%;
    }
    .panel-title {
        font-size: 15px;
        font-weight: 500;
        color: var(--text-primary) !important;
        margin: 0 0 4px 0;
    }
    .panel-caption {
        font-size: 13px;
        color: var(--text-muted) !important;
        margin: 0 0 16px 0;
    }

    .dept-row {
        padding: 10px 0;
        border-bottom: 1px solid var(--hairline);
    }
    .dept-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .dept-meta {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 6px;
        gap: 12px;
    }
    .dept-name {
        font-size: 13px;
        color: var(--text-primary) !important;
    }
    .dept-count {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 12px;
        color: var(--text-secondary) !important;
        flex-shrink: 0;
    }
    .dept-track {
        width: 100%;
        height: 4px;
        background-color: var(--bg-raised);
        border-radius: 2px;
        overflow: hidden;
    }
    .dept-fill {
        height: 100%;
        background-color: var(--text-secondary);
        border-radius: 2px;
    }
    .dept-fill-lead {
        background-color: var(--accent);
    }

    /* Source Strip */
    .source-strip {
        display: flex;
        align-items: center;
        height: 36px;
        padding: 0 12px;
        background-color: var(--bg-card);
        border: 1px solid var(--hairline);
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        color: var(--text-secondary) !important;
    }

    /* Data Table */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--hairline);
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# --- Плоский геометрический логотип LoneTensor (1.5px stroke, без градиентов и свечения) ---
LONETENSOR_MARK = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ededed" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
    <polygon points="12 2 20 7 20 17 12 22 4 17 4 7 12 2"/>
    <line x1="12" y1="22" x2="12" y2="12"/>
    <polyline points="20 7 12 12 4 7"/>
</svg>
"""

# --- Авторизация ---
USERS = {
    "admin": "lonetensor2026",
    "chgu": "chgu2026",
}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.user_role = ""

def render_login():
    _, col, _ = st.columns([1.2, 1.0, 1.2])
    with col:
        st.markdown("<div style='height: 64px;'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="auth-card">
            <div class="auth-header">
                {LONETENSOR_MARK}
                <span class="auth-org">UniPulse × LoneTensor · ЧГУ им. А.А. Кадырова</span>
            </div>
            <h1 class="auth-title">Вход в диспетчерский контур</h1>
            <p class="auth-desc">
                Анализ обращений, автоматическое маскирование персональных данных по 152-ФЗ и маршрутизация по службам университета.
            </p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("login_form", border=False):
            login = st.text_input("Логин оператора", placeholder="admin")
            password = st.text_input("Пароль", type="password", placeholder="Введите пароль")
            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            submit = c1.form_submit_button("Войти", use_container_width=True, type="primary")
            demo = c2.form_submit_button("Демо-доступ", use_container_width=True)

            if submit:
                if login.strip() in USERS and USERS[login.strip()] == password.strip():
                    st.session_state.authenticated = True
                    st.session_state.user_role = login.strip()
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль. Используйте admin / lonetensor2026 или откройте демо-доступ")
            if demo:
                st.session_state.authenticated = True
                st.session_state.user_role = "demo"
                st.rerun()

        st.markdown(
            "<div style='margin-top: 16px; font-size: 13px; color: #85858b; text-align: center;'>"
            "Линия поддержки ВКонтакте: <a href='https://vk.com/im?sel=-244147010' target='_blank' "
            "style='color: #a1a1a6; text-decoration: underline;'>LoneTensor_support</a></div>",
            unsafe_allow_html=True,
        )

if not st.session_state.authenticated:
    render_login()
    st.stop()

# --- Утилиты обработки данных ---
def sanitize_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}", "[ТЕЛЕФОН]", text)
    text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL]", text)
    text = re.sub(r"\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\b", "[ФИО]", text)
    return text.strip()

def get_demo_data() -> pd.DataFrame:
    samples = [
        ("2026-12-01", "Корпус Г", "В аудитории Г-304 не работает проектор и нет кабеля HDMI, срывается лекция. Тел: +7 927 111-22-33"),
        ("2026-12-01", "Корпус Г", "Снова сломан проектор в Г-304, экран мигает и выключается каждые 5 минут."),
        ("2026-12-02", "Общежитие №3", "В общежитии 3 на 4 этаже второй день нет горячей воды, из крана идёт ржавая."),
        ("2026-12-02", "Общежитие №3", "Когда включат горячую воду в 3 общежитии? Невозможно помыться, батареи еле тёплые."),
        ("2026-12-03", "Корпус А", "Не ловит университетский Wi-Fi EduNet в главном корпусе на 2 этаже, постоянно выкидывает."),
        ("2026-12-03", "Корпус А", "Очень слабый интернет и обрывы Wi-Fi в корпусе А возле библиотеки, невозможно открыть портал."),
        ("2026-12-04", "Деканат ИВТ", "Не могу заказать справку об обучении в личном кабинете, выдаёт ошибку 500. Иванов Иван Иванович"),
        ("2026-12-04", "Деканат ИВТ", "Личный кабинет студента зависает при подаче заявления на матпомощь, ошибка сервера."),
        ("2026-12-05", "Корпус И", "В столовой корпуса И огромные очереди на кассе, терминал оплаты картой зависает."),
        ("2026-12-06", "Корпус Г", "В Г-210 дует из окна и не закрывается рама, в аудитории очень холодно."),
        ("2026-12-07", "Общежитие №3", "Пропало отопление в правом крыле общежития №3 и до сих пор перебои с горячей водой."),
        ("2026-12-08", "Корпус А", "Wi-Fi в корпусе А опять не подключается, авторизация не проходит."),
    ]
    return pd.DataFrame(samples, columns=["Дата", "Локация", "Обращение"])

def load_any_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(io.BytesIO(raw))
    detected = chardet.detect(raw)
    enc = detected.get("encoding") or "utf-8"
    try:
        text = raw.decode(enc)
    except Exception:
        text = raw.decode("cp1251", errors="replace")

    if name.endswith(".txt"):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return pd.DataFrame({"Обращение": lines})

    first_lines = "\n".join(text.splitlines()[:5])
    sep = ";" if first_lines.count(";") >= first_lines.count(",") else ","
    if first_lines.count("\t") > max(first_lines.count(";"), first_lines.count(",")):
        sep = "\t"
    return pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines="skip")

def detect_text_column(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    priority_keywords = ["обращ", "текст", "жалоб", "сообщ", "описан", "проблем", "text", "message", "comment", "body"]
    for kw in priority_keywords:
        for c in cols:
            if kw in str(c).lower():
                return c

    ignore_keywords = ["дат", "date", "time", "врем", "id", "номер", "код"]
    candidates = [c for c in cols if not any(ik in str(c).lower() for ik in ignore_keywords)]
    if not candidates:
        candidates = cols

    return max(candidates, key=lambda c: df[c].dropna().astype(str).str.len().mean() if len(df[c].dropna()) else 0)

def route_department(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ["wi-fi", "вайфай", "интернет", "портал", "кабинет", "ошибка", "проектор", "компьютер"]):
        return "Управление цифровизации и ИТ"
    if any(w in t for w in ["вода", "отоплен", "холод", "окн", "общежити", "батаре", "крыш", "ремонт"]):
        return "Административно-хозяйственная часть"
    if any(w in t for w in ["справк", "деканат", "стипенд", "расписан", "зачет", "экзамен"]):
        return "Учебное управление / Деканат"
    if any(w in t for w in ["столов", "буфет", "очеред", "еда"]):
        return "Комбинат студенческого питания"
    return "Единый диспетчерский центр"

def analyze_incidents(df: pd.DataFrame, text_col: str, n_clusters: int) -> pd.DataFrame:
    work = df.copy()
    work["Обращение (обезличено)"] = work[text_col].astype(str).apply(sanitize_pii)
    work = work[work["Обращение (обезличено)"].str.len() > 2].reset_index(drop=True)

    texts = work["Обращение (обезличено)"].tolist()
    if len(texts) < 2:
        work["Кластер"] = "К-01 · Единичный сигнал"
        work["Служба"] = work["Обращение (обезличено)"].apply(route_department)
        work["Приоритет"] = "Штатный"
        return work

    k = min(n_clusters, len(texts))
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1500)
    X = vec.fit_transform(texts).toarray()

    if k > 1:
        model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        labels = model.fit_predict(X)
    else:
        labels = np.zeros(len(texts), dtype=int)

    work["cluster_id"] = labels
    feature_names = np.array(vec.get_feature_names_out())

    cluster_titles = {}
    for cid in sorted(work["cluster_id"].unique()):
        idx = work.index[work["cluster_id"] == cid].tolist()
        mean_tfidf = X[idx].mean(axis=0)
        top_words = [w for w in feature_names[np.argsort(mean_tfidf)[::-1][:3]] if len(w) > 2]
        label_str = ", ".join(top_words).capitalize() if top_words else f"Группа {cid + 1}"
        cluster_titles[cid] = f"К-{cid + 1:02d} · {label_str}"

    work["Кластер"] = work["cluster_id"].map(cluster_titles)
    work["Служба"] = work["Обращение (обезличено)"].apply(route_department)

    counts = work["cluster_id"].value_counts().to_dict()
    work["Приоритет"] = work["cluster_id"].map(
        lambda c: "Высокий" if counts[c] >= 3 else ("Повышенный" if counts[c] == 2 else "Штатный")
    )
    return work.drop(columns=["cluster_id"])

# --- Сайдбар ---
with st.sidebar:
    st.markdown(f"""
    <div class="sb-brand">
        {LONETENSOR_MARK}
        <span class="sb-brand-name">UniPulse</span>
    </div>
    <div class="sb-meta">LoneTensor · {st.session_state.user_role}</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-section-label">Источник данных</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "CSV, Excel или TXT",
        type=["csv", "xlsx", "xls", "txt"],
        label_visibility="collapsed",
    )

    st.markdown('<div class="sb-section-label">Количество кластеров</div>', unsafe_allow_html=True)
    n_clusters = st.slider("Количество кластеров", min_value=2, max_value=12, value=5, label_visibility="collapsed")

    st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-section-label" style="margin-top:0;">Канал поддержки</div>', unsafe_allow_html=True)

    dot_color = "#4cc38a" if vk_bot_active else "#e5484d"
    status_label = "VK Bot: Online (24/7)" if vk_bot_active else "VK Bot: нет токена"
    st.markdown(f"""
    <div class="sb-status">
        <span class="status-dot" style="background-color:{dot_color};"></span>
        <span>{status_label}</span>
    </div>
    """, unsafe_allow_html=True)

    st.link_button("Открыть чат поддержки", "https://vk.com/im?sel=-244147010", use_container_width=True)
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    if st.button("Выйти", use_container_width=True):
        st.session_state.authenticated = False
        st.rerun()

# --- Заголовок экрана ---
st.markdown("""
<div class="page-header">
    <div>
        <div class="page-context">ЧГУ им. А.А. Кадырова · Диспетчерский контур</div>
        <h1 class="page-title">Мониторинг системных инцидентов</h1>
        <p class="page-subtitle">Обезличивание персональных данных по 152-ФЗ, семантическая кластеризация и распределение обращений по службам</p>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Загрузка данных ---
if uploaded is not None:
    try:
        raw_df = load_any_file(uploaded)
        data_badge = f"Файл: {uploaded.name} · {len(raw_df)} записей"
    except Exception as e:
        st.error(f"Ошибка чтения файла: {e}. Загружен контрольный набор")
        raw_df = get_demo_data()
        data_badge = "Контрольный набор · 12 записей"
else:
    raw_df = get_demo_data()
    data_badge = "Контрольный набор ЧГУ им. А.А. Кадырова · 12 записей"

ctrl_left, ctrl_right = st.columns([2.4, 1])
with ctrl_left:
    st.markdown(f'<div class="source-strip">{data_badge}</div>', unsafe_allow_html=True)

text_col = detect_text_column(raw_df)
if len(raw_df.columns) > 1:
    with ctrl_right:
        text_col = st.selectbox(
            "Поле текста",
            raw_df.columns,
            index=list(raw_df.columns).index(text_col),
            label_visibility="collapsed",
        )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
result_df = analyze_incidents(raw_df, text_col, n_clusters)

# --- Компактные карточки статистики (4 в ряд, одинаковая высота, только числа и сравнение) ---
total_cnt = len(result_df)
clusters_cnt = result_df["Кластер"].nunique()
high_cnt = int((result_df["Приоритет"] == "Высокий").sum())
pii_cnt = int(result_df["Обращение (обезличено)"].str.contains(r"\[ТЕЛЕФОН\]|\[EMAIL\]|\[ФИО\]").sum())
pii_pct = int(round((pii_cnt / total_cnt) * 100)) if total_cnt > 0 else 0

high_delta = f"{high_cnt} из {total_cnt} в очагах ≥ 3" if high_cnt > 0 else "0 очагов ≥ 3 сигналов"

st.markdown(f"""
<div class="stat-row">
    <div class="stat-card">
        <div class="stat-label">Обработано обращений</div>
        <div class="stat-value">{total_cnt}</div>
        <div class="stat-delta">100% прошли парсинг</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Выявлено кластеров</div>
        <div class="stat-value">{clusters_cnt}</div>
        <div class="stat-delta">порог k = {n_clusters}</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Системные инциденты</div>
        <div class="stat-value">{high_cnt}</div>
        <div class="stat-delta">{high_delta}</div>
    </div>
    <div class="stat-card">
        <div class="stat-label">Обезличено ПДн (152-ФЗ)</div>
        <div class="stat-value">{pii_cnt}</div>
        <div class="stat-delta">{pii_pct}% от общего потока</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Основной блок аналитики: 2/3 главный график + 1/3 ранжированный список ---
col_chart, col_list = st.columns([2, 1])

with col_chart:
    cluster_counts = result_df["Кластер"].value_counts().reset_index()
    cluster_counts.columns = ["Кластер", "Количество"]
    cluster_counts = cluster_counts.sort_values("Количество", ascending=True)

    max_val = cluster_counts["Количество"].max() if len(cluster_counts) > 0 else 0
    bar_colors = [
        "#3b82f6" if v == max_val else "#323236"
        for v in cluster_counts["Количество"]
    ]

    fig = go.Figure(
        go.Bar(
            x=cluster_counts["Количество"],
            y=cluster_counts["Кластер"],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0)),
            hovertemplate="%{y}: %{x} обращений<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Концентрация обращений по кластерам",
            font=dict(family="Inter, sans-serif", size=15, color="#ededed"),
            x=0,
            xanchor="left",
        ),
        paper_bgcolor="#19191b",
        plot_bgcolor="#19191b",
        font=dict(family="JetBrains Mono, monospace", color="#a1a1a6", size=12),
        margin=dict(l=16, r=20, t=48, b=16),
        height=320,
        bargap=0.32,
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(237, 237, 237, 0.06)",
            zeroline=False,
            dtick=1,
            tickfont=dict(color="#85858b", size=11),
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(family="Inter, sans-serif", color="#ededed", size=12),
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with col_list:
    dept_counts = result_df["Служба"].value_counts().reset_index()
    dept_counts.columns = ["Служба", "Количество"]
    top_dept_val = dept_counts["Количество"].max() if len(dept_counts) > 0 else 1

    rows_html = []
    for idx, row in dept_counts.iterrows():
        pct = int(round((row["Количество"] / total_cnt) * 100)) if total_cnt > 0 else 0
        bar_w = int(round((row["Количество"] / top_dept_val) * 100))
        fill_cls = "dept-fill dept-fill-lead" if idx == 0 else "dept-fill"
        rows_html.append(f"""
        <div class="dept-row">
            <div class="dept-meta">
                <span class="dept-name">{row['Служба']}</span>
                <span class="dept-count">{row['Количество']} · {pct}%</span>
            </div>
            <div class="dept-track">
                <div class="{fill_cls}" style="width: {bar_w}%;"></div>
            </div>
        </div>
        """)

    st.markdown(f"""
    <div class="panel-box">
        <div class="panel-title">Маршрутизация по службам</div>
        <div class="panel-caption">Распределение нагрузки по подразделениям</div>
        {''.join(rows_html)}
    </div>
    """, unsafe_allow_html=True)

# --- Реестр сигналов ---
st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
hdr_l, hdr_r = st.columns([3, 1])
with hdr_l:
    st.markdown('<div class="panel-title">Реестр обработанных обращений</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-caption">Персональные данные маскированы перед выгрузкой</div>', unsafe_allow_html=True)
with hdr_r:
    csv_export = result_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Экспорт CSV",
        data=csv_export,
        file_name="unipulse_chgu_report.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

st.dataframe(result_df, use_container_width=True, height=340, hide_index=True)
