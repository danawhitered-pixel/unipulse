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
        ("2026-12-01", "Корпус Г", "В аудитории Г-304 не работает проектор и нет кабеля HDMI, срывается лекция. Тел: +7 927 111-22-33"),
        ("2026-12-01", "Корпус Г", "Снова сломан проектор в Г-304, экран мигает и выключается каждые 5 минут."),
        ("2026-12-02", "Общежитие №3", "В общежитии 3 на 4 этаже второй день нет горячей воды, из крана идёт ржавая."),
        ("2026-12-02", "Общежитие №3", "Когда включат горячую воду в 3 общежитии? Невозможно помыться, батареи еле тёплые."),
        ("2026-12-03", "Корпус А", "Не ловит университетский Wi-Fi EduNet в главном корпусе на 2 этаже, постоянно выкидывает."),
        ("2026-12-03", "Корпус А", "Очень слабый интернет и обрывы Wi-Fi в корпусе А возле библиотеки, невозможно открыть портал."),
        ("2026-12-04", "Деканат ИВТ", "Не могу заказать справку об обучении в личном кабинете, выдаёт ошибку 500. Иванов Иван Иванович"),
        ("2026-12-04", "Деканат ИВТ", "Личный кабинет студента зависает при подаче заявления на матпомощь, ошибка сервера."),
        ("2026-12-05", "Корпус И", "В столовой корпуса И огромные очереди на кассе, терминал оплаты картой зависает."),
        ("2026-12-06", "Корпус Г", "В Г-210 искрит розетка у доски и пахнет проводкой, опасно проводить пару."),
        ("2026-12-07", "Общежитие №3", "Пропало отопление в правом крыле общежития №3 и до сих пор перебои с горячей водой."),
        ("2026-12-08", "Корпус А", "Wi-Fi в корпусе А опять не подключается, авторизация не проходит."),
    ]
    df = pd.DataFrame(samples, columns=["Дата", "Локация", "Обращение"])
    df["Источник"] = "База ЧГУ"
    df["Статус"] = "Новый"
    df["vk_user_id"] = np.nan
    df["vk_ticket_id"] = np.nan
    return df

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

    df["Источник"] = f"Файл: {uploaded_file.name}"
    if "Статус" not in df.columns:
        df["Статус"] = "Новый"
    df["vk_user_id"] = np.nan
    df["vk_ticket_id"] = np.nan
    return df

def detect_text_column(df: pd.DataFrame) -> str:
    cols = [c for c in df.columns if c not in ("Источник", "Статус", "vk_user_id", "vk_ticket_id")]
    if not cols:
        return df.columns[0]
    priority_keywords = ["обращ", "текст", "жалоб", "сообщ", "описан", "проблем", "text", "message", "comment", "body"]
    for kw in priority_keywords:
        for c in cols:
            if kw in str(c).lower():
                return c
    ignore_keywords = ["дат", "date", "time", "врем", "id", "номер", "код", "локац"]
    candidates = [c for c in cols if not any(ik in str(c).lower() for ik in ignore_keywords)] or cols
    return max(candidates, key=lambda c: df[c].dropna().astype(str).str.len().mean() if len(df[c].dropna()) else 0)

def analyze_incidents(df: pd.DataFrame, text_col: str, n_clusters: int) -> pd.DataFrame:
    work = df.copy()
    work["Обращение (обезличено)"] = work[text_col].astype(str).apply(sanitize_pii)
    work = work[work["Обращение (обезличено)"].str.len() > 2].reset_index(drop=True)

    # Авто-NER локации
    existing_locs = work["Локация"].tolist() if "Локация" in work.columns else [""] * len(work)
    work["Локация (NER)"] = [
        extract_location(txt, loc)
        for txt, loc in zip(work["Обращение (обезличено)"], existing_locs)
    ]

    texts = work["Обращение (обезличено)"].tolist()
    if len(texts) < 2:
        work["cluster_id"] = 0
        cluster_titles = {0: "К-01 · Входящий сигнал"}
    else:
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
    risks, prios, slas = [], [], []
    for txt, cid in zip(work["Обращение (обезличено)"], work["cluster_id"]):
        sc, pr, sl = calc_risk_and_sla(txt, counts[cid])
        risks.append(sc)
        prios.append(pr)
        slas.append(sl)

    work["Индекс риска"] = risks
    work["Приоритет"] = prios
    work["SLA"] = slas

    # Применяем вручную обновлённые статусы для файловых записей
    for idx, row in work.iterrows():
        if pd.isna(row.get("vk_ticket_id")) and row["Кластер"] in st.session_state.cluster_statuses:
            work.at[idx, "Статус"] = st.session_state.cluster_statuses[row["Кластер"]]

    return work.drop(columns=["cluster_id"])

# --- Сайдбар ---
live_vk_df = load_vk_incidents()
vk_count = len(live_vk_df)

with st.sidebar:
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom:6px;">
        {WOLF_SVG}
        <div>
            <div style="font-size:16px; font-weight:700; color:#F8FAFC;">UniPulse</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:#38BDF8;">LoneTensor · {st.session_state.user_role}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:12px; font-weight:600; color:#94A3B8; margin-bottom:6px;'>Загрузка файла (CSV / XLSX / TXT)</div>", unsafe_allow_html=True)
    sb_uploaded = st.file_uploader(
        "Файл из сайдбара",
        type=["csv", "xlsx", "xls", "txt"],
        label_visibility="collapsed",
        key="sb_uploader",
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    include_vk = st.checkbox(f"Подмешивать живой ВК-поток ({vk_count})", value=True)
    only_vk = st.checkbox("Показать только живые из ВК", value=False, disabled=(vk_count == 0))

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:12px; font-weight:600; color:#94A3B8; margin-bottom:4px;'>Количество кластеров</div>", unsafe_allow_html=True)
    n_clusters = st.slider("Кластеры", min_value=2, max_value=12, value=5, label_visibility="collapsed")

    st.markdown("<hr style='border-color:rgba(148,163,184,0.14); margin:16px 0;'>", unsafe_allow_html=True)
    bot_color = "#10B981" if vk_bot_active else "#EF4444"
    bot_text = f"VK Bot: Online · {vk_count} live" if vk_bot_active else "VK Bot: нет токена"
    st.markdown(
        f"<div style='font-family:\"JetBrains Mono\",monospace; font-size:12px; color:{bot_color}; margin-bottom:10px;'>● {bot_text}</div>",
        unsafe_allow_html=True,
    )
    st.link_button("Написать боту ВК (тест)", "https://vk.com/im?sel=-244147010", use_container_width=True)
    if vk_count > 0:
        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        if st.button("Очистить живые заявки ВК", use_container_width=True):
            clear_vk_inbox()
            st.rerun()

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if st.button("Выйти из системы", use_container_width=True, key="btn_logout"):
        st.session_state.authenticated = False
        st.rerun()

# --- Шапка экрана ---
st.markdown("""
<div class="hero-bar">
    <div class="hero-kicker">● ЧГУ ИМ. А.А. КАДЫРОВА · АВТОНОМНЫЙ КОНТУР РЕАГИРОВАНИЯ</div>
    <h1 class="hero-title">Радар системных инцидентов UniPulse</h1>
    <p class="hero-desc">Живой поток ВК → Защита ПДн (152-ФЗ) → Детектор ЧП и NER локаций → Служебные записки и обратная связь</p>
</div>
""", unsafe_allow_html=True)

# --- Верхняя панель действий (Живой поток + Файл всегда доступны) ---
bar_c1, bar_c2, bar_c3, bar_c4 = st.columns([1.9, 1.0, 0.85, 0.85])

with bar_c3:
    if st.button(f"Обновить ВК ({vk_count})", use_container_width=True, key="btn_refresh_vk"):
        st.rerun()

with bar_c4:
    btn_label = "Скрыть загрузчик" if st.session_state.show_inline_uploader else "Загрузить файл"
    if st.button(btn_label, use_container_width=True, type="primary", key="toggle_inline_upload"):
        st.session_state.show_inline_uploader = not st.session_state.show_inline_uploader
        st.rerun()

inline_uploaded = None
if st.session_state.show_inline_uploader:
    inline_uploaded = st.file_uploader(
        "Выберите файл обращений (CSV, Excel .xlsx/.xls или TXT)",
        type=["csv", "xlsx", "xls", "txt"],
        key="inline_uploader",
    )

active_file = inline_uploaded if inline_uploaded is not None else sb_uploaded

if only_vk and vk_count > 0:
    raw_df = live_vk_df.copy()
    data_badge = f"Режим LIVE: только обращения из ВК ({vk_count})"
else:
    if active_file is not None:
        try:
            base_df = load_any_file(active_file)
            base_label = f"Файл {active_file.name} ({len(base_df)})"
        except Exception as e:
            st.error(f"Не удалось прочитать файл: {e}. Загружен контрольный поток.")
            base_df = get_demo_data()
            base_label = f"База ЧГУ ({len(base_df)})"
    else:
        base_df = get_demo_data()
        base_label = f"База ЧГУ им. А.А. Кадырова ({len(base_df)})"

    if include_vk and vk_count > 0:
        base_text_col = detect_text_column(base_df)
        vk_aligned = live_vk_df.copy()
        if base_text_col != "Обращение":
            vk_aligned = vk_aligned.rename(columns={"Обращение": base_text_col})
        raw_df = pd.concat([vk_aligned, base_df], ignore_index=True)
        data_badge = f"LIVE ВК ({vk_count}) + {base_label}"
    else:
        raw_df = base_df
        data_badge = base_label

with bar_c1:
    st.markdown(
        f"<div style='background:#111726; border:1px solid rgba(148,163,184,0.16); border-radius:10px; "
        f"padding:9px 14px; font-family:\"JetBrains Mono\",monospace; font-size:12px; color:#CBD5E1; height:40px; "
        f"display:flex; align-items:center;'>{data_badge}</div>",
        unsafe_allow_html=True,
    )

text_col = detect_text_column(raw_df)
selectable_cols = [c for c in raw_df.columns if c not in ("Источник", "Статус", "vk_user_id", "vk_ticket_id")]
with bar_c2:
    if len(selectable_cols) > 1:
        text_col = st.selectbox(
            "Колонка текста",
            selectable_cols,
            index=selectable_cols.index(text_col) if text_col in selectable_cols else 0,
            label_visibility="collapsed",
        )

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
result_df = analyze_incidents(raw_df, text_col, n_clusters)

# --- 6. Детектор ЧП: автоматический баннер немедленной эскалации ---
emergencies = result_df[result_df["Приоритет"] == "Критический (ЧП)"]
if not emergencies.empty:
    top_em = emergencies.iloc[0]
    st.markdown(f"""
    <div class="emergency-banner">
        <div>
            <div class="em-title">⚠️ ДЕТЕКТОР ЧП: ОБНАРУЖЕН КРИТИЧЕСКИЙ ИНЦИДЕНТ (РИСК {top_em['Индекс риска']}/100)</div>
            <div class="em-body">
                <b>{top_em['Локация (NER)']}</b> → {top_em['Служба']}: «{top_em['Обращение (обезличено)'][:140]}»
                (всего критических сигналов: {len(emergencies)})
            </div>
        </div>
        <div class="em-sla">SLA: {top_em['SLA']}</div>
    </div>
    """, unsafe_allow_html=True)

# --- KPI сетка ---
total_cnt = len(result_df)
clusters_cnt = result_df["Кластер"].nunique()
crit_cnt = int(result_df["Приоритет"].isin(["Критический (ЧП)", "Высокий (системный)"]).sum())
pii_cnt = int(result_df["Обращение (обезличено)"].str.contains(r"\[ТЕЛЕФОН\]|\[EMAIL\]|\[ФИО\]").sum())
max_risk = int(result_df["Индекс риска"].max()) if total_cnt > 0 else 0

crit_tag = f"<span class='kpi-tag tag-red'>Риск {max_risk}/100</span>" if crit_cnt > 0 else "<span class='kpi-tag tag-green'>Норма</span>"

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Входящий поток</span><span class="kpi-tag tag-cyan">{vk_count} live ВК</span></div>
        <div class="kpi-num">{total_cnt}</div>
        <div class="kpi-sub">обращений обработано</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Системные кластеры</span><span class="kpi-tag tag-cyan">k={n_clusters}</span></div>
        <div class="kpi-num">{clusters_cnt}</div>
        <div class="kpi-sub">очагов выделено ИИ</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">ЧП и массовые сбои</span>{crit_tag}</div>
        <div class="kpi-num">{crit_cnt}</div>
        <div class="kpi-sub">требуют быстрой реакции</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Защита ПДн (152-ФЗ)</span><span class="kpi-tag tag-green">Активно</span></div>
        <div class="kpi-num">{pii_cnt}</div>
        <div class="kpi-sub">записей обезличено</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Вкладки ---
tab_analytics, tab_heatmap, tab_actions, tab_registry = st.tabs([
    "Аналитика и маршрутизация",
    "Тепловая карта кампуса (NER)",
    "Реагирование, ВК-ответ и служебки",
    "Реестр обращений и экспорт",
])

with tab_analytics:
    g1, g2 = st.columns([1.25, 1])

    with g1:
        cluster_agg = (
            result_df.groupby("Кластер", as_index=False)
            .agg(Количество=("Обращение (обезличено)", "count"), Макс_риск=("Индекс риска", "max"))
            .sort_values(["Количество", "Макс_риск"], ascending=[True, True])
        )
        bar_colors = [
            "#EF4444" if r >= 75 else ("#38BDF8" if c >= 3 else "#3B4A6B")
            for c, r in zip(cluster_agg["Количество"], cluster_agg["Макс_риск"])
        ]

        fig_bar = go.Figure(
            go.Bar(
                x=cluster_agg["Количество"],
                y=cluster_agg["Кластер"],
                orientation="h",
                marker=dict(color=bar_colors, line=dict(width=0)),
                customdata=cluster_agg["Макс_риск"],
                hovertemplate="<b>%{y}</b><br>Обращений: %{x}<br>Индекс риска: %{customdata}/100<extra></extra>",
            )
        )
        fig_bar.update_layout(
            title=dict(text="Концентрация инцидентов и индекс ЧП", font=dict(size=15, color="#F8FAFC"), x=0),
            paper_bgcolor="#111726",
            plot_bgcolor="#111726",
            font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
            margin=dict(l=16, r=18, t=48, b=16),
            height=340,
            bargap=0.3,
            xaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.08)", zeroline=False, dtick=1, tickfont=dict(color="#94A3B8")),
            yaxis=dict(showgrid=False, tickfont=dict(color="#F8FAFC")),
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with g2:
        dept_counts = result_df["Служба"].value_counts().reset_index()
        dept_counts.columns = ["Служба", "Обращений"]

        fig_pie = px.pie(
            dept_counts,
            names="Служба",
            values="Обращений",
            hole=0.62,
            color_discrete_sequence=["#38BDF8", "#818CF8", "#0284C7", "#6366F1", "#334155"],
        )
        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent",
            textfont=dict(color="#07090F", size=12),
            marker=dict(line=dict(color="#111726", width=2)),
            hovertemplate="<b>%{label}</b><br>Обращений: %{value} (%{percent})<extra></extra>",
        )
        fig_pie.update_layout(
            title=dict(text="Маршрутизация по службам ЧГУ им. А.А. Кадырова", font=dict(size=15, color="#F8FAFC"), x=0),
            paper_bgcolor="#111726",
            font=dict(family="Inter, sans-serif", color="#F8FAFC", size=12),
            margin=dict(l=16, r=16, t=48, b=16),
            height=340,
            legend=dict(orientation="v", yanchor="middle", y=0.5, font=dict(size=11.5, color="#CBD5E1")),
        )
        st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

with tab_heatmap:
    pivot = pd.crosstab(result_df["Локация (NER)"], result_df["Служба"])
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[[0.0, "#0D111C"], [0.35, "#1E3A5F"], [0.7, "#0284C7"], [1.0, "#EF4444"]],
            text=pivot.values,
            texttemplate="%{text}",
            textfont=dict(color="#F8FAFC", size=13),
            hovertemplate="Локация: <b>%{y}</b><br>Служба: <b>%{x}</b><br>Инцидентов: %{z}<extra></extra>",
            showscale=True,
        )
    )
    fig_hm.update_layout(
        title=dict(text="Тепловая карта очагов: Локация (авто-NER) × Служба ЧГУ им. А.А. Кадырова", font=dict(size=15, color="#F8FAFC"), x=0),
        paper_bgcolor="#111726",
        plot_bgcolor="#111726",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=16, r=16, t=48, b=16),
        height=380,
        xaxis=dict(tickfont=dict(color="#CBD5E1")),
        yaxis=dict(tickfont=dict(color="#F8FAFC")),
    )
    st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})

with tab_actions:
    # Сортируем кластеры по максимальному риску, чтобы ЧП были первыми
    ordered_clusters = (
        result_df.groupby("Кластер")["Индекс риска"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    selected_cluster = st.selectbox("Выберите кластер для реагирования и формирования документа", ordered_clusters)
    c_df = result_df[result_df["Кластер"] == selected_cluster]

    top_dept = c_df["Служба"].mode().iloc[0]
    top_risk = int(c_df["Индекс риска"].max())
    top_prio = c_df.sort_values("Индекс риска", ascending=False)["Приоритет"].iloc[0]
    top_sla = c_df.sort_values("Индекс риска", ascending=False)["SLA"].iloc[0]
    c_locs = c_df["Локация (NER)"].unique().tolist()
    c_quotes = c_df["Обращение (обезличено)"].tolist()
    vk_rows = c_df[c_df["vk_user_id"].notna()]

    act_l, act_r = st.columns([1.05, 1.15])

    with act_l:
        st.markdown("#### Замкнутый цикл: статус и уведомление в ВК")
        st.markdown(
            f"<div style='font-size:13px; color:#94A3B8; margin-bottom:12px;'>"
            f"Служба: <b style='color:#F8FAFC'>{top_dept}</b> · Риск: <b style='color:#38BDF8'>{top_risk}/100</b> · "
            f"Заявок из ВК в кластере: <b style='color:#10B981'>{len(vk_rows)}</b></div>",
            unsafe_allow_html=True,
        )
        new_status = st.selectbox("Новый статус инцидента", ["Новый", "В работе", "Решено"], index=1)
        dispatch_note = st.text_area(
            "Комментарий диспетчера (уйдёт заявителям в ВК)",
            placeholder="Например: Бригада ИТ-службы направлена в аудиторию, ориентировочное время устранения — 40 минут.",
            height=90,
        )
        if st.button("Применить статус и уведомить в ВК", type="primary", use_container_width=True):
            st.session_state.cluster_statuses[selected_cluster] = new_status
            ticket_ids = vk_rows["vk_ticket_id"].dropna().astype(int).tolist()
            user_ids = vk_rows["vk_user_id"].dropna().astype(int).tolist()
            update_vk_tickets_status(ticket_ids, new_status)
            sent_cnt = send_vk_notifications(user_ids, selected_cluster, top_dept, new_status, dispatch_note)
            if sent_cnt > 0:
                st.success(f"Статус обновлён на «{new_status}». Отправлено уведомлений в ВК: {sent_cnt}.")
            else:
                st.success(f"Статус кластера обновлён на «{new_status}». (В этом кластере нет живых заявок из ВК для рассылки.)")

    with act_r:
        st.markdown("#### Автогенератор служебной записки (ЧГУ им. А.А. Кадырова)")
        quotes_html = "".join(f"<li>{escape(q)}</li>" for q in c_quotes[:5])
        st.markdown(f"""
        <div class="memo-preview">
            <div style="text-align:right; color:#94A3B8; font-size:12px;">
                Руководителю подразделения: <b>{escape(top_dept)}</b><br/>
                ФГБОУ ВО «ЧГУ им. А.А. Кадырова»
            </div>
            <div style="text-align:center; font-weight:700; color:#F8FAFC; margin:12px 0 8px 0;">СЛУЖЕБНАЯ ЗАПИСКА</div>
            <div><b>Кластер:</b> {escape(selected_cluster)}</div>
            <div><b>Критичность:</b> {escape(top_prio)} · <b>Индекс риска:</b> {top_risk}/100 · <b>SLA:</b> {escape(top_sla)}</div>
            <div><b>Локации (NER):</b> {escape(', '.join(c_locs))}</div>
            <div style="margin-top:8px;"><b>Обезличенные сигналы (152-ФЗ):</b></div>
            <ul style="margin:4px 0 0 18px; padding:0;">{quotes_html}</ul>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        docx_bytes = build_memo_docx(top_dept, selected_cluster, top_prio, top_sla, top_risk, c_locs, c_quotes)
        st.download_button(
            label="Скачать служебную записку (.docx)",
            data=docx_bytes,
            file_name=f"sluzhebnaya_zapiska_chgu_{datetime.datetime.now().strftime('%d%m_%H%M')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary",
            use_container_width=True,
        )

with tab_registry:
    f1, f2, f3 = st.columns([1.4, 1, 0.8])
    with f1:
        search_q = st.text_input("Поиск по тексту", placeholder="Например: искрит, проектор, общежитие, Wi-Fi...", label_visibility="collapsed")
    with f2:
        dept_filter = st.selectbox("Фильтр по службе", ["Все службы"] + sorted(result_df["Служба"].unique().tolist()), label_visibility="collapsed")
    with f3:
        export_cols = [c for c in result_df.columns if c not in ("vk_user_id", "vk_ticket_id")]
        csv_export = result_df[export_cols].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Скачать отчёт CSV",
            data=csv_export,
            file_name="unipulse_kadyrov_report.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )

    filtered_df = result_df[export_cols].copy()
    if dept_filter != "Все службы":
        filtered_df = filtered_df[filtered_df["Служба"] == dept_filter]
    if search_q.strip():
        filtered_df = filtered_df[filtered_df["Обращение (обезличено)"].str.contains(search_q.strip(), case=False, na=False)]

    st.dataframe(filtered_df, use_container_width=True, height=380, hide_index=True)
