import datetime
import io
import json
import os
import random
import re
import sqlite3
import threading
import time
import zipfile
from xml.sax.saxutils import escape

import chardet
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import vk_api
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from vk_api.bot_longpoll import VkBotEventType, VkBotLongPoll

st.set_page_config(
    page_title="UniPulse × LoneTensor — ЧГУ им. А.А. Кадырова",
    page_icon="🐺",
    layout="wide",
    initial_sidebar_state="expanded",
)

GROUP_ID = 244147010
DB_PATH = "unipulse_live.db"
DB_LOCK = threading.Lock()

EMERGENCY_KEYWORDS = [
    "искрит", "дым", "пожар", "замыкан", "затопил", "прорвал", "газ",
    "обруш", "авари", "травм", "скорая", "опасн", "бьет током", "бьёт током",
]
SEVERE_KEYWORDS = [
    "срывается", "невозможно", "ошибка 500", "второй день", "третий день",
    "нет горячей воды", "пропало отопление", "не работает", "холодно", "отключ", "сломан",
]

# --- 1. Потокобезопасное хранилище живого потока ВК (SQLite) ---
def init_live_db():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vk_inbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                vk_user_id INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                location TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Новый'
            )
        """)
        conn.commit()
        conn.close()

init_live_db()

# --- 2. Ядро санитизации, NER локаций, маршрутизации и ЧП-скоринга ---
def sanitize_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}", "[ТЕЛЕФОН]", text)
    text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL]", text)
    text = re.sub(r"\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\b", "[ФИО]", text)
    return text.strip()

def extract_location(text: str, existing_loc: str = "") -> str:
    if isinstance(existing_loc, str) and existing_loc.strip() and existing_loc.strip().lower() not in ("nan", "none", "-", "не указана"):
        return existing_loc.strip()
    t = str(text)
    m_obsh = re.search(r"общежити[еяию]\s*№?\s*(\d+)", t, re.IGNORECASE)
    if m_obsh:
        return f"Общежитие №{m_obsh.group(1)}"
    m_obsh_rev = re.search(r"(\d+)\s*общежити", t, re.IGNORECASE)
    if m_obsh_rev:
        return f"Общежитие №{m_obsh_rev.group(1)}"
    m_corp = re.search(r"корпус[еау]?\s*([А-ЯA-Z0-9]+)", t, re.IGNORECASE)
    if m_corp:
        return f"Корпус {m_corp.group(1).upper()}"
    if re.search(r"главн\w*\s+корпус", t, re.IGNORECASE):
        return "Главный корпус"
    m_aud = re.search(r"(?:ауд\.?|аудитори[яию]|каб\.?)\s*([А-ЯA-Z])-?(\d{2,4})", t, re.IGNORECASE)
    if m_aud:
        return f"Корпус {m_aud.group(1).upper()}"
    m_short_aud = re.search(r"\b([А-Я])-\d{3}\b", t)
    if m_short_aud:
        return f"Корпус {m_short_aud.group(1).upper()}"
    if re.search(r"деканат", t, re.IGNORECASE):
        return "Деканат"
    if re.search(r"столов|буфет", t, re.IGNORECASE):
        return "Столовая"
    if re.search(r"библиотек", t, re.IGNORECASE):
        return "Библиотека"
    if re.search(r"личный кабинет|портал|сайт", t, re.IGNORECASE):
        return "Цифровой контур (ЛК)"
    return "Кампус (общий)"

def route_department(text: str) -> str:
    t = str(text).lower()
    if any(w in t for w in ["wi-fi", "вайфай", "интернет", "портал", "кабинет", "ошибка", "проектор", "компьютер", "терминал"]):
        return "Управление цифровизации и ИТ"
    if any(w in t for w in ["вода", "отоплен", "холод", "окн", "общежити", "батаре", "крыш", "ремонт", "искрит", "дым", "проводк", "труб", "затопил", "прорвал", "пожар"]):
        return "Административно-хозяйственная часть"
    if any(w in t for w in ["справк", "деканат", "стипенд", "расписан", "зачет", "экзамен", "матпомощ"]):
        return "Учебное управление / Деканат"
    if any(w in t for w in ["столов", "буфет", "очеред", "еда"]):
        return "Комбинат студенческого питания"
    return "Единый диспетчерский центр"

def calc_risk_and_sla(text: str, cluster_size: int):
    t = str(text).lower()
    has_emergency = any(w in t for w in EMERGENCY_KEYWORDS)
    has_severe = any(w in t for w in SEVERE_KEYWORDS)
    score = min(cluster_size * 12, 40)
    if has_emergency:
        score += 60
    elif has_severe:
        score += 30
    score = min(score, 100)

    if has_emergency or score >= 75:
        return score, "Критический (ЧП)", "2 часа"
    if cluster_size >= 3 or score >= 50:
        return score, "Высокий (системный)", "8 часов"
    if cluster_size == 2 or score >= 30:
        return score, "Повышенный", "24 часа"
    return score, "Штатный", "72 часа"

def save_vk_incident(vk_user_id: int, raw_text: str) -> int:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    loc = extract_location(raw_text)
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        cur = conn.execute(
            "INSERT INTO vk_inbox (created_at, vk_user_id, raw_text, location, status) VALUES (?, ?, ?, ?, 'Новый')",
            (now_str, int(vk_user_id), raw_text, loc),
        )
        ticket_id = cur.lastrowid
        conn.commit()
        conn.close()
    return ticket_id

def load_vk_incidents() -> pd.DataFrame:
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        df = pd.read_sql_query(
            "SELECT id AS vk_ticket_id, created_at AS Дата, location AS Локация, "
            "raw_text AS Обращение, vk_user_id, status AS Статус "
            "FROM vk_inbox ORDER BY id DESC",
            conn,
        )
        conn.close()
    if not df.empty:
        df["Источник"] = "ВК-бот (Live)"
    return df

def update_vk_tickets_status(ticket_ids, new_status: str):
    if not ticket_ids:
        return
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        placeholders = ",".join("?" for _ in ticket_ids)
        conn.execute(f"UPDATE vk_inbox SET status = ? WHERE id IN ({placeholders})", [new_status, *ticket_ids])
        conn.commit()
        conn.close()

def clear_vk_inbox():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("DELETE FROM vk_inbox")
        conn.commit()
        conn.close()

def get_vk_token() -> str:
    try:
        t = st.secrets.get("VK_GROUP_TOKEN", "")
        if t:
            return t
    except Exception:
        pass
    return os.environ.get("VK_GROUP_TOKEN", "")

def send_vk_notifications(user_ids, cluster_name: str, dept: str, new_status: str, note: str = "") -> int:
    token = get_vk_token()
    if not token or not user_ids:
        return 0
    vk = vk_api.VkApi(token=token).get_api()
    sent = 0
    extra = f"\nКомментарий диспетчера: {note.strip()}" if note.strip() else ""
    msg = (
        f"🔔 Обновление по вашему обращению (UniPulse × ЧГУ им. А.А. Кадырова)\n"
        f"Кластер: {cluster_name}\n"
        f"Ответственная служба: {dept}\n"
        f"Новый статус: {new_status}{extra}"
    )
    unique_ids = set(int(u) for u in user_ids if pd.notna(u) and int(u) > 0)
    for uid in unique_ids:
        try:
            vk.messages.send(user_id=uid, message=msg, random_id=random.randint(1, 2_147_483_647))
            sent += 1
        except Exception:
            pass
    return sent

# --- 3. Генератор служебной записки (.docx без внешних зависимостей) ---
def build_memo_docx(dept: str, cluster_name: str, priority: str, sla: str, risk_max: int, locations: list, quotes: list) -> bytes:
    today_str = datetime.datetime.now().strftime("%d.%m.%Y")
    memo_num = datetime.datetime.now().strftime("%H%M")
    dept_dative = {
        "Управление цифровизации и ИТ": "Начальнику Управления цифровизации и ИТ",
        "Административно-хозяйственная часть": "Начальнику административно-хозяйственной части",
        "Учебное управление / Деканат": "Начальнику Учебного управления / Деканату",
        "Комбинат студенческого питания": "Руководителю Комбината студенческого питания",
        "Единый диспетчерский центр": "Руководителю Единого диспетчерского центра",
    }.get(dept, f"Руководителю подразделения ({dept})")

    header_lines = [
        dept_dative,
        "ФГБОУ ВО «ЧГУ им. А.А. Кадырова»",
        "от диспетчерского контура UniPulse × LoneTensor",
    ]
    loc_str = ", ".join(sorted(set(locations))) if locations else "Не уточнена"
    body_paragraphs = [
        (f"Исх. № УП-{memo_num} от {today_str}", True),
        (f"О выявлении инцидента: {cluster_name}", True),
        (
            f"Автоматизированным аналитическим контуром UniPulse зафиксирована концентрация обращений "
            f"(всего сигналов: {len(quotes)}), отнесённых к зоне ответственности подразделения «{dept}».",
            False,
        ),
        (f"Уровень критичности: {priority} (индекс эскалации: {risk_max}/100, нормативный SLA: {sla}).", True),
        (f"Выявленные локации (авто-NER): {loc_str}.", False),
        ("Сводка обращений (персональные данные обезличены в соответствии с 152-ФЗ):", True),
    ]
    for i, q in enumerate(quotes[:12], 1):
        body_paragraphs.append((f"{i}. {q}", False))
    body_paragraphs.append((
        f"Просим организовать проверку и устранение указанных неисправностей в пределах нормативного срока ({sla}) "
        f"с обновлением статуса заявки в системе UniPulse для автоматического уведомления заявителей.",
        False,
    ))
    body_paragraphs.append((f"Дата формирования: {today_str}   |   Система мониторинга UniPulse × LoneTensor", True))

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    def make_p(text, bold=False, align="left", size_half_pt=24, space_after=120):
        b_tag = "<w:b/>" if bold else ""
        return (
            f'<w:p><w:pPr><w:jc w:val="{align}"/><w:spacing w:after="{space_after}"/></w:pPr>'
            f'<w:r><w:rPr>{b_tag}<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>'
            f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(str(text))}</w:t></w:r></w:p>'
        )

    p_xml = [make_p(line, align="right", space_after=50) for line in header_lines]
    p_xml.append(make_p("", space_after=160))
    p_xml.append(make_p("СЛУЖЕБНАЯ ЗАПИСКА", bold=True, align="center", size_half_pt=28, space_after=200))
    for txt, is_b in body_paragraphs:
        p_xml.append(make_p(txt, bold=is_b, align="left" if is_b else "both", space_after=120))

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(p_xml)}'
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="850" w:bottom="1134" w:left="1701"/></w:sectPr>'
        '</w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()

# --- 4. Автономный фоновый воркер ВК-бота (Живой приём заявок в SQLite) ---
def _make_vk_keyboard():
    return json.dumps({
        "one_time": False,
        "buttons": [
            [
                {"action": {"type": "text", "label": "Сообщить о проблеме"}, "color": "positive"},
                {"action": {"type": "text", "label": "Не открывается сайт"}, "color": "secondary"},
            ],
            [
                {"action": {"type": "text", "label": "Как загрузить файл?"}, "color": "primary"},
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
                    raw_text = msg.get("text", "").strip()
                    low = raw_text.lower()

                    if not raw_text:
                        continue
                    if low in ("начать", "start", "привет", "здравствуйте"):
                        reply = (
                            "Добро пожаловать в UniPulse × LoneTensor (ЧГУ им. А.А. Кадырова).\n"
                            "Напишите описание проблемы одним сообщением (укажите корпус или аудиторию) — "
                            "оно сразу попадёт на радар диспетчера с защитой ПДн по 152-ФЗ."
                        )
                    elif "как загрузить" in low:
                        reply = (
                            "Нажмите «Загрузить файл» в верхней панели или боковом меню UniPulse "
                            "и выберите таблицу CSV, Excel (.xlsx) или TXT. Кодировка и разделители определятся автоматически."
                        )
                    elif "не открывается сайт" in low:
                        reply = (
                            "Адрес панели мониторинга: https://unipulsetensor.streamlit.app\n"
                            "Если сервер перешёл в режим ожидания после простоя, подождите 15–20 секунд."
                        )
                    elif low == "сообщить о проблеме":
                        reply = (
                            "Опишите проблему прямо в следующем сообщении (например: «В корпусе Г-304 не работает проектор» "
                            "или «В общежитии №3 прорвало трубу»). Заявка автоматически уйдёт на радар ЧГУ им. А.А. Кадырова."
                        )
                    elif "о системе lonetensor" in low:
                        reply = (
                            "UniPulse × LoneTensor — интеллектуальный контур мониторинга ЧГУ им. А.А. Кадырова: "
                            "обезличивание ПДн (152-ФЗ), детектор ЧП, TF-IDF кластеризация и обратная связь в ВК."
                        )
                    else:
                        # Реальное обращение -> в живую БД радара!
                        ticket_id = save_vk_incident(user_id, raw_text)
                        clean_preview = sanitize_pii(raw_text)
                        loc = extract_location(clean_preview)
                        dept = route_department(clean_preview)
                        score, prio, sla = calc_risk_and_sla(clean_preview, 1)
                        reply = (
                            f"✅ Обращение #{ticket_id} принято на радар UniPulse (ЧГУ им. А.А. Кадырова).\n"
                            f"Локация: {loc}\n"
                            f"Контур: {dept}\n"
                            f"Приоритет: {prio} (риск {score}/100, SLA: {sla})\n"
                            f"Персональные данные защищены по 152-ФЗ. Вы получите уведомление при смене статуса."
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
    token = get_vk_token()
    if not token:
        return False
    t = threading.Thread(target=_vk_bot_loop, args=(token,), daemon=True)
    t.start()
    return True

vk_bot_active = start_vk_bot_background()

# --- 5. Современный дизайн LoneTensor (Obsidian Navy + Cyan/Indigo + Anti-Break CSS) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-void: #07090F;
        --bg-surface: #0D111C;
        --bg-card: #111726;
        --bg-elevated: #182034;
        --border-subtle: rgba(148, 163, 184, 0.14);
        --border-accent: rgba(56, 189, 248, 0.38);
        --text-main: #F8FAFC;
        --text-sub: #CBD5E1;
        --text-dim: #94A3B8;
        --cyan: #38BDF8;
        --indigo: #818CF8;
        --emerald: #10B981;
        --red: #EF4444;
        --ease: cubic-bezier(0.16, 1, 0.3, 1);
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background-color: var(--bg-void) !important;
        color: var(--text-main) !important;
        -webkit-font-smoothing: antialiased;
    }

    #MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stStatusWidget"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    [data-testid="collapsedControl"], [data-testid="stExpandSidebarButton"] {
        background-color: var(--bg-elevated) !important;
        border: 1px solid var(--border-accent) !important;
        border-radius: 10px !important;
        color: var(--cyan) !important;
        visibility: visible !important;
        opacity: 1 !important;
    }

    .block-container {
        padding: 1.5rem 2.25rem 3rem 2.25rem !important;
        max-width: 1440px !important;
    }

    section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
        background-color: var(--bg-surface) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }

    /* Все поля ввода, текстовые области и выпадающие списки */
    [data-testid="stTextInput"] > div,
    [data-testid="stTextInput"] > div > div,
    [data-testid="stTextInput"] div[data-baseweb="input"],
    [data-testid="stTextInput"] div[data-baseweb="base-input"],
    [data-testid="stTextArea"] textarea,
    div[data-baseweb="select"] > div {
        background-color: #131929 !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 10px !important;
        color: #F8FAFC !important;
        transition: border-color 180ms var(--ease), box-shadow 180ms var(--ease) !important;
    }
    [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: var(--cyan) !important;
        box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.15) !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        background-color: transparent !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
        caret-color: #38BDF8 !important;
        font-size: 14px !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #64748B !important;
        -webkit-text-fill-color: #64748B !important;
    }
    [data-testid="stTextInput"] button {
        background-color: transparent !important;
        color: #94A3B8 !important;
    }
    [data-testid="stTextInput"] label p,
    [data-testid="stSelectbox"] label p,
    [data-testid="stTextArea"] label p {
        color: #CBD5E1 !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }

    ul[data-baseweb="menu"] {
        background-color: #131929 !important;
        border: 1px solid var(--border-accent) !important;
        border-radius: 10px !important;
    }
    ul[data-baseweb="menu"] li {
        color: #F8FAFC !important;
    }
    ul[data-baseweb="menu"] li:hover {
        background-color: #1E293B !important;
    }

    [data-testid="stAlert"] {
        background-color: rgba(239, 68, 68, 0.12) !important;
        border: 1px solid rgba(239, 68, 68, 0.4) !important;
        border-radius: 10px !important;
    }
    [data-testid="stAlert"] * {
        color: #FCA5A5 !important;
    }

    [data-testid="stFileUploader"] section {
        background-color: #111726 !important;
        border: 1px dashed rgba(56, 189, 248, 0.35) !important;
        border-radius: 12px !important;
        padding: 14px !important;
    }
    [data-testid="stFileUploader"] section * {
        color: #CBD5E1 !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        border-radius: 8px !important;
    }

    button[kind="primary"], [data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #0284C7 0%, #4F46E5 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        height: 40px !important;
        transition: opacity 160ms var(--ease), transform 120ms var(--ease) !important;
    }
    button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
        opacity: 0.92 !important;
    }
    button[kind="primary"]:active, [data-testid="stBaseButton-primary"]:active {
        transform: scale(0.97) !important;
    }
    button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
    }

    button[kind="secondary"], [data-testid="stBaseButton-secondary"], a[data-testid="stBaseLinkButton-secondary"] {
        background-color: #131929 !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        height: 40px !important;
        transition: border-color 160ms var(--ease), background-color 160ms var(--ease), transform 120ms var(--ease) !important;
    }
    button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover, a[data-testid="stBaseLinkButton-secondary"]:hover {
        background-color: #1C253B !important;
        border-color: var(--cyan) !important;
    }
    button[kind="secondary"]:active, [data-testid="stBaseButton-secondary"]:active {
        transform: scale(0.97) !important;
    }
    button[kind="secondary"] *, [data-testid="stBaseButton-secondary"] *, a[data-testid="stBaseLinkButton-secondary"] * {
        color: #F8FAFC !important;
    }

    /* Карточка входа */
    .login-box {
        background: linear-gradient(180deg, #111726 0%, #0C101B 100%);
        border: 1px solid var(--border-subtle);
        border-top: 1px solid var(--border-accent);
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 18px;
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 14px;
    }
    .brand-title {
        font-size: 18px;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .brand-title span { color: #38BDF8; }
    .brand-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.25);
        padding: 2px 8px;
        border-radius: 999px;
    }
    .login-h1 { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; color: #F8FAFC; margin: 0 0 6px 0; }
    .login-sub { font-size: 13.5px; color: #94A3B8; line-height: 1.5; margin: 0; }

    /* Шапка и баннер ЧП */
    .hero-bar {
        background: linear-gradient(90deg, #111726 0%, #0E1422 100%);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid var(--cyan);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .hero-kicker { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #38BDF8; margin-bottom: 4px; }
    .hero-title { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; color: #F8FAFC; margin: 0; }
    .hero-desc { font-size: 13px; color: #94A3B8; margin: 4px 0 0 0; }

    .emergency-banner {
        background: linear-gradient(90deg, rgba(239, 68, 68, 0.18) 0%, rgba(127, 29, 29, 0.14) 100%);
        border: 1px solid rgba(239, 68, 68, 0.45);
        border-left: 4px solid #EF4444;
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .em-title { font-size: 14px; font-weight: 700; color: #FCA5A5; }
    .em-body { font-size: 13px; color: #FEE2E2; margin-top: 2px; }
    .em-sla {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
        color: #FFFFFF;
        background: #DC2626;
        padding: 4px 10px;
        border-radius: 8px;
    }

    /* KPI */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 20px;
    }
    @media (max-width: 960px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
    .kpi-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 14px;
        padding: 18px 20px;
        transition: border-color 180ms var(--ease);
    }
    .kpi-card:hover { border-color: var(--border-accent); }
    .kpi-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
    .kpi-label { font-size: 13px; color: #94A3B8; font-weight: 500; }
    .kpi-tag { font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 2px 8px; border-radius: 999px; }
    .tag-cyan { background: rgba(56, 189, 248, 0.12); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.25); }
    .tag-red { background: rgba(239, 68, 68, 0.14); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.35); }
    .tag-green { background: rgba(16, 185, 129, 0.12); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.25); }
    .kpi-num { font-variant-numeric: tabular-nums; font-size: 30px; font-weight: 700; letter-spacing: -0.03em; color: #F8FAFC; line-height: 1.1; }
    .kpi-sub { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: #64748B; margin-top: 8px; }

    /* Карточка предпросмотра служебки */
    .memo-preview {
        background: #0B0F1A;
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 20px;
        font-family: 'Inter', sans-serif;
        font-size: 13px;
        color: #CBD5E1;
        line-height: 1.55;
    }

    /* Tabs */
    [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: var(--bg-surface);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border-subtle);
        margin-bottom: 16px;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 16px !important;
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 13.5px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #182034 !important;
        color: #38BDF8 !important;
    }
    [data-baseweb="tab-highlight"] { display: none !important; }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

WOLF_SVG = """
<svg width="32" height="32" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
  <defs>
    <linearGradient id="ltGrad" x1="8" y1="8" x2="56" y2="56" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#818CF8"/>
    </linearGradient>
  </defs>
  <polygon points="14,10 24,22 40,22 50,10 54,32 44,50 32,56 20,50 10,32" stroke="url(#ltGrad)" stroke-width="2.5" fill="rgba(56,189,248,0.08)"/>
  <polyline points="24,22 32,34 40,22" stroke="url(#ltGrad)" stroke-width="2" fill="none"/>
  <polyline points="10,32 24,36 32,56 40,36 54,32" stroke="url(#ltGrad)" stroke-width="1.8" fill="none"/>
  <circle cx="24" cy="30" r="2.2" fill="#38BDF8"/>
  <circle cx="40" cy="30" r="2.2" fill="#818CF8"/>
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
if "show_inline_uploader" not in st.session_state:
    st.session_state.show_inline_uploader = False
if "cluster_statuses" not in st.session_state:
    st.session_state.cluster_statuses = {}

def render_login():
    _, col, _ = st.columns([1.15, 1.0, 1.15])
    with col:
        st.markdown("<div style='height: 48px;'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="login-box">
            <div class="brand-row">
                {WOLF_SVG}
                <div>
                    <div class="brand-title">Lone<span>Tensor</span> · UniPulse</div>
                    <div style="font-size: 12px; color: #94A3B8;">ЧГУ им. А.А. Кадырова</div>
                </div>
                <span class="brand-badge" style="margin-left:auto;">LIVE v3.0</span>
            </div>
            <h1 class="login-h1">Вход в систему мониторинга</h1>
            <p class="login-sub">
                Живой приём обращений из ВК, детектор ЧП, маскирование ПДн по 152-ФЗ и автогенерация служебных записок.
            </p>
        </div>
        """, unsafe_allow_html=True)

        login = st.text_input("Идентификатор оператора", placeholder="admin", key="login_user")
        password = st.text_input("Ключ доступа", type="password", placeholder="Введите пароль или нажмите «Демо-доступ»", key="login_pass")
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Войти", use_container_width=True, type="primary", key="btn_login"):
                if login.strip() in USERS and USERS[login.strip()] == password.strip():
                    st.session_state.authenticated = True
                    st.session_state.user_role = login.strip()
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль. Введите admin / lonetensor2026 или нажмите «Демо-доступ».")
        with c2:
            if st.button("Демо-доступ", use_container_width=True, key="btn_demo"):
                st.session_state.authenticated = True
                st.session_state.user_role = "demo"
                st.rerun()

        st.markdown(
            "<div style='margin-top: 18px; font-size: 13px; color: #94A3B8; text-align: center;'>"
            "Живой бот поддержки ВКонтакте: <a href='https://vk.com/im?sel=-244147010' target='_blank' "
            "style='color: #38BDF8; text-decoration: none; font-weight: 500;'>LoneTensor_support →</a></div>",
            unsafe_allow_html=True,
        )

if not st.session_state.authenticated:
    render_login()
    st.stop()

# --- Данные и анализ ---
def get_demo_data() -> pd.DataFrame:
    samples = [
        ("2026-12-01", "Корпус Г", "В аудитории Г-3
