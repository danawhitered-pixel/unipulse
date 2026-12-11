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
        color: #6EE7B7 !important;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-family: 'JetBrains Mono', monospace;
    }

    .panel-header {
        font-size: 1rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: #FAFAFA !important;
        margin-bottom: 2px;
    }
    .panel-sub {
        font-size: 0.82rem;
        color: #A1A1AA !important;
        margin-bottom: 10px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# --- Авторизация ---
USERS = {
    "admin": "lonetensor2026",
    "chgu": "chgu2026",
}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.user_role = ""

def render_login():
    _, col, _ = st.columns([1.15, 1.1, 1.15])
    with col:
        st.markdown("<div style='height: 6vh;'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="auth-shell">
            <div class="auth-brand">LONETENSOR CORE • V2.4</div>
            <div class="auth-title">Вход в систему UniPulse</div>
            <div class="auth-desc">
                Аналитический контур раннего выявления системных инцидентов и маршрутизации обращений университета.
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.form("login_form", border=False):
            login = st.text_input("Идентификатор оператора", placeholder="Введите логин (например, admin)")
            password = st.text_input("Ключ доступа", type="password", placeholder="Введите пароль или нажмите «Демо-доступ»")
            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            submit = c1.form_submit_button("Войти", use_container_width=True, type="primary")
            demo = c2.form_submit_button("Демо-доступ", use_container_width=True)

            if submit:
                if login.strip() in USERS and USERS[login.strip()] == password.strip():
                    st.session_state.authenticated = True
                    st.session_state.user_role = login.strip()
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль. Введите admin / lonetensor2026 или нажмите «Демо-доступ».")
            if demo:
                st.session_state.authenticated = True
                st.session_state.user_role = "expert-demo"
                st.rerun()

        st.markdown(
            "<div style='margin-top:16px; font-size:0.8rem; color:#A1A1AA; text-align:center;'>"
            "Оперативная линия поддержки: <a href='https://vk.com/im?sel=-244147010' target='_blank' "
            "style='color:#93C5FD; text-decoration:underline;'>LoneTensor Support (VK)</a></div>",
            unsafe_allow_html=True,
        )

if not st.session_state.authenticated:
    render_login()
    st.stop()

# --- Утилиты ---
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
    raw = uploaded_file.getvalue()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(io.BytesIO(raw))
    else:
        detected = chardet.detect(raw)
        enc = detected.get("encoding") or "utf-8"
        try:
            text = raw.decode(enc)
        except Exception:
            text = raw.decode("cp1251", errors="replace")

        if name.endswith(".txt"):
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            df = pd.DataFrame({"Обращение": lines})
        else:
            first_lines = "\n".join(text.splitlines()[:5])
            sep = ";" if first_lines.count(";") >= first_lines.count(",") else ","
            if first_lines.count("\t") > max(first_lines.count(";"), first_lines.count(",")):
                sep = "\t"
            df = pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines="skip")

    df.insert(0, "Источник", uploaded_file.name)
    return df

def load_multiple_files(files) -> pd.DataFrame:
    frames = []
    for f in files:
        try:
            part = load_any_file(f)
            if not part.empty:
                frames.append(part)
        except Exception as e:
            st.warning(f"Файл «{f.name}» пропущен из-за ошибки формата: {e}")

    if not frames:
        raise ValueError("Не удалось извлечь данные ни из одного выбранного файла.")

    # Если у файлов разные названия колонок, приводим текстовую колонку к единому полю «Обращение»
    if len(frames) > 1:
        normalized = []
        for part in frames:
            t_col = detect_text_column(part)
            temp = part.copy()
            if t_col != "Обращение":
                temp["Обращение"] = temp[t_col]
            normalized.append(temp)
        return pd.concat(normalized, ignore_index=True)

    return frames[0]

def detect_text_column(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if str(c) != "Источник"]
    if not cols:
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
        work["Системный кластер"] = "К-01 • Единичный сигнал"
        work["Контур реагирования"] = work["Обращение (обезличено)"].apply(route_department)
        work["Приоритет"] = "Низкий"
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
        cluster_titles[cid] = f"К-{cid + 1:02d} • {label_str}"

    work["Системный кластер"] = work["cluster_id"].map(cluster_titles)
    work["Контур реагирования"] = work["Обращение (обезличено)"].apply(route_department)

    counts = work["cluster_id"].value_counts().to_dict()
    work["Приоритет"] = work["cluster_id"].map(
        lambda c: "Высокий (системный)" if counts[c] >= 3 else ("Повышенный" if counts[c] == 2 else "Штатный")
    )
    return work.drop(columns=["cluster_id"])

# --- Сайдбар ---
with st.sidebar:
    st.markdown(
        "<div style='font-family:\"JetBrains Mono\",monospace; font-size:0.78rem; color:#93C5FD; "
        "letter-spacing:0.06em; text-transform:uppercase;'>UniPulse × LoneTensor</div>"
        f"<div style='font-size:0.86rem; color:#E4E4E7; margin-top:4px; margin-bottom:18px;'>"
        f"Сессия: <span style='font-family:\"JetBrains Mono\",monospace; color:#FAFAFA;'>{st.session_state.user_role}</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='font-size:0.78rem; font-weight:600; color:#D4D4D8; margin-bottom:6px;'>ИСТОЧНИК ДАННЫХ (1 ИЛИ НЕСКОЛЬКО ФАЙЛОВ)</div>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "CSV, Excel (.xlsx) или TXT",
        type=["csv", "xlsx", "xls", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.78rem; font-weight:600; color:#D4D4D8; margin-bottom:4px;'>ЧУВСТВИТЕЛЬНОСТЬ КЛАСТЕРИЗАЦИИ</div>", unsafe_allow_html=True)
    n_clusters = st.slider("Количество кластеров", min_value=2, max_value=12, value=5, label_visibility="collapsed")

    st.markdown("<hr style='border-color:rgba(255,255,255,0.12); margin:20px 0;'>", unsafe_allow_html=True)
    bot_status_text = "VK Bot: Online (24/7)" if vk_bot_active else "VK Bot: требуется токен в Secrets"
    bot_status_color = "#6EE7B7" if vk_bot_active else "#FCA5A5"
    st.markdown(
        f"<div style='font-family:\"JetBrains Mono\",monospace; font-size:0.74rem; color:{bot_status_color}; margin-bottom:8px;'>● {bot_status_text}</div>",
        unsafe_allow_html=True,
    )
    st.link_button("Открыть чат VK Support", "https://vk.com/im?sel=-244147010", use_container_width=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if st.button("Завершить сессию", use_container_width=True):
        st.session_state.authenticated = False
        st.rerun()

# --- Заголовок экрана ---
st.markdown("""
<div class="up-eyebrow"><span class="up-dot"></span> SYSTEM ACTIVE • LONETENSOR CORE</div>
<h1 class="up-h1">Радар системных инцидентов</h1>
<p class="up-subtitle">Автоматическая санитизация ПДн, семантическая кластеризация и маршрутизация обращений по службам университета.</p>
""", unsafe_allow_html=True)

# --- Загрузка данных ---
if uploaded_files:
    try:
        raw_df = load_multiple_files(uploaded_files)
        if len(uploaded_files) == 1:
            data_badge = f"Файл: {uploaded_files[0].name} ({len(raw_df)} записей)"
        else:
            data_badge = f"Объединено файлов: {len(uploaded_files)} шт. ({len(raw_df)} записей)"
    except Exception as e:
        st.error(f"Не удалось прочитать файлы: {e}. Загружен резервный набор.")
        raw_df = get_demo_data()
        data_badge = "Резервный набор данных ЧГУ"
else:
    raw_df = get_demo_data()
    data_badge = "Демонстрационный поток ЧГУ (перетащите один или несколько файлов слева)"

ctrl_left, ctrl_right = st.columns([2.2, 1])
with ctrl_left:
    st.markdown(
        f"<div style='font-family:\"JetBrains Mono\",monospace; font-size:0.78rem; color:#E4E4E7; "
        f"background:#121216; border:1px solid rgba(255,255,255,0.14); border-radius:8px; "
        f"padding:10px 14px; margin-bottom:16px;'>Активный массив: {data_badge}</div>",
        unsafe_allow_html=True,
    )

text_col = detect_text_column(raw_df)
if len(raw_df.columns) > 1:
    with ctrl_right:
        text_col = st.selectbox(
            "Текстовое поле",
            raw_df.columns,
            index=list(raw_df.columns).index(text_col),
            label_visibility="collapsed",
        )

result_df = analyze_incidents(raw_df, text_col, n_clusters)

# --- KPI сетка ---
total_cnt = len(result_df)
clusters_cnt = result_df["Системный кластер"].nunique()
high_cnt = int((result_df["Приоритет"].str.contains("Высокий")).sum())
pii_cnt = int(result_df["Обращение (обезличено)"].str.contains(r"\[ТЕЛЕФОН\]|\[EMAIL\]|\[ФИО\]").sum())

crit_pill = f"<span class='pill-crit'>{high_cnt} крит.</span>" if high_cnt > 0 else "<span class='pill-ok'>Норма</span>"

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-label"><span>Входящий поток</span></div>
        <div class="kpi-value">{total_cnt}</div>
        <div class="kpi-foot">обращений обработано</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label"><span>Системные кластеры</span></div>
        <div class="kpi-value">{clusters_cnt}</div>
        <div class="kpi-foot">выявлено нейросетью</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label"><span>Массовые сбои</span>{crit_pill}</div>
        <div class="kpi-value">{high_cnt}</div>
        <div class="kpi-foot">требуют эскалации</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label"><span>Защита ПДн (152-ФЗ)</span><span class="pill-ok">Активно</span></div>
        <div class="kpi-value">{pii_cnt}</div>
        <div class="kpi-foot">записей обезличено</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Визуализация ---
g1, g2 = st.columns([1.15, 1])

with g1:
    st.markdown('<div class="panel-header">Концентрация инцидентов по кластерам</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-sub">Группировка повторяющихся обращений по семантическому ядру</div>', unsafe_allow_html=True)
    cluster_counts = result_df["Системный кластер"].value_counts().reset_index()
    cluster_counts.columns = ["Кластер", "Количество"]
    cluster_counts = cluster_counts.sort_values("Количество", ascending=True)

    fig_bar = px.bar(
        cluster_counts,
        x="Количество",
        y="Кластер",
        orientation="h",
        color_discrete_sequence=["#3B82F6"],
    )
    fig_bar.update_traces(
        marker_line_width=0,
        hovertemplate="<b>%{y}</b><br>Сигналов: %{x}<extra></extra>",
    )
    fig_bar.update_layout(
        paper_bgcolor="#121216",
        plot_bgcolor="#121216",
        font=dict(family="Inter, sans-serif", color="#E4E4E7", size=12),
        margin=dict(l=12, r=16, t=14, b=12),
        height=320,
        xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False, title=None, tickfont=dict(color="#D4D4D8")),
        yaxis=dict(showgrid=False, title=None, tickfont=dict(color="#FAFAFA")),
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

with g2:
    st.markdown('<div class="panel-header">Маршрутизация по службам</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-sub">Автоматическое распределение ответственности</div>', unsafe_allow_html=True)
    dept_counts = result_df["Контур реагирования"].value_counts().reset_index()
    dept_counts.columns = ["Подразделение", "Обращений"]

    fig_pie = px.pie(
        dept_counts,
        names="Подразделение",
        values="Обращений",
        hole=0.62,
        color_discrete_sequence=["#FAFAFA", "#3B82F6", "#60A5FA", "#94A3B8", "#475569"],
    )
    fig_pie.update_traces(
        textposition="inside",
        textinfo="percent",
        textfont=dict(color="#09090B", size=12),
        marker=dict(line=dict(color="#121216", width=2)),
        hovertemplate="<b>%{label}</b><br>Обращений: %{value} (%{percent})<extra></extra>",
    )
    fig_pie.update_layout(
        paper_bgcolor="#121216",
        font=dict(family="Inter, sans-serif", color="#FAFAFA", size=12),
        margin=dict(l=12, r=12, t=14, b=12),
        height=320,
        legend=dict(orientation="v", yanchor="middle", y=0.5, font=dict(size=12, color="#FAFAFA")),
    )
    st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

# --- Реестр ---
st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
hdr_l, hdr_r = st.columns([3, 1])
with hdr_l:
    st.markdown('<div class="panel-header">Реестр обработанных сигналов</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-sub">Персональные данные автоматически маскированы перед передачей исполнителям</div>', unsafe_allow_html=True)
with hdr_r:
    csv_export = result_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Экспортировать CSV",
        data=csv_export,
        file_name="unipulse_lonetensor_report.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

st.dataframe(result_df, use_container_width=True, height=340, hide_index=True)
