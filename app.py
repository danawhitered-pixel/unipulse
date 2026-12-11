import datetime
import inspect
import io
import json
import os
import random
import re
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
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
DB_PATH = "unipulse_site.db"
DB_LOCK = threading.Lock()

EMERGENCY_KEYWORDS = [
    "искрит", "дым", "пожар", "замыкан", "затопил", "прорвал", "газ", "утечк",
    "обруш", "авари", "травм", "скорая", "опасн", "бьет током", "бьёт током",
    "эвакуац", "горит", "чс", "срочно", "нет света", "обесточ", "взрыв",
]
SEVERE_KEYWORDS = [
    "срывается", "невозможно", "ошибка 500", "второй день", "третий день",
    "нет горячей воды", "пропало отопление", "не работает", "холодно", "отключ", "сломан",
]


def render_html(html: str):
    """Удаляет все ведущие пробелы и склеивает HTML в одну строку, чтобы Markdown никогда не рисовал блок кода."""
    compact = "".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_css(css: str):
    """Безопасная вставка CSS без ведущих пробелов в строках."""
    cleaned = "\n".join(line.strip() for line in css.splitlines() if line.strip())
    st.markdown(f"<style>\n{cleaned}\n</style>", unsafe_allow_html=True)


# --- 1. База обращений и ЧС на самом сайте (SQLite) ---
def init_site_db():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS site_incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                author_role TEXT NOT NULL,
                location TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Новый'
            )
        """)
        conn.commit()
        conn.close()


init_site_db()


def save_site_incident(author_role: str, raw_text: str, source: str = "Чат-строка сайта", location: str = "") -> int:
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    loc = extract_location(raw_text, location)
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        cur = conn.execute(
            "INSERT INTO site_incidents (created_at, author_role, location, raw_text, source, status) "
            "VALUES (?, ?, ?, ?, ?, 'Новый')",
            (now_str, author_role, loc, raw_text, source),
        )
        ticket_id = cur.lastrowid
        conn.commit()
        conn.close()
    return ticket_id


def load_site_incidents() -> pd.DataFrame:
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        df = pd.read_sql_query(
            "SELECT id AS ticket_id, created_at AS Дата, author_role AS Роль, location AS Локация, "
            "raw_text AS Обращение, source AS Источник, status AS Статус "
            "FROM site_incidents ORDER BY id DESC",
            conn,
        )
        conn.close()
    return df


def update_site_tickets_status(ticket_ids, new_status: str):
    if not ticket_ids:
        return
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        placeholders = ",".join("?" for _ in ticket_ids)
        conn.execute(f"UPDATE site_incidents SET status = ? WHERE id IN ({placeholders})", [new_status, *ticket_ids])
        conn.commit()
        conn.close()


def clear_site_incidents():
    with DB_LOCK:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("DELETE FROM site_incidents")
        conn.commit()
        conn.close()


# --- 2. Ядро: санитизация ПДн (152-ФЗ), авто-NER локаций, маршрутизация и детектор ЧС ---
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
    if any(w in t for w in ["искрит", "дым", "пожар", "замыкан", "газ", "утечк", "обруш", "эвакуац", "горит", "травм", "скорая", "бьет током", "бьёт током", "взрыв"]):
        return "Служба безопасности и ЧС / АХЧ"
    if any(w in t for w in ["wi-fi", "вайфай", "интернет", "портал", "кабинет", "ошибка", "проектор", "компьютер", "терминал"]):
        return "Управление цифровизации и ИТ"
    if any(w in t for w in ["вода", "отоплен", "холод", "окн", "общежити", "батаре", "крыш", "ремонт", "проводк", "труб", "затопил", "прорвал", "нет света", "обесточ"]):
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
        score += 65
    elif has_severe:
        score += 30
    score = min(score, 100)

    if has_emergency or score >= 75:
        return score, "Критический (ЧС)", "2 часа"
    if cluster_size >= 3 or score >= 50:
        return score, "Высокий (системный)", "8 часов"
    if cluster_size == 2 or score >= 30:
        return score, "Повышенный", "24 часа"
    return score, "Штатный", "72 часа"


# --- 3. Всеядный парсер (принимает любые файлы: CSV, XLSX, DOCX, TXT, JSON, LOG, PDF, фото и др.) ---
def detect_text_column(df: pd.DataFrame) -> str:
    skip = {"Источник", "Статус", "Роль", "ticket_id"}
    cols = [c for c in df.columns if c not in skip]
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


def _decode_bytes(raw: bytes) -> str:
    detected = chardet.detect(raw[:100000])
    enc = detected.get("encoding") or "utf-8"
    for candidate in (enc, "utf-8", "cp1251", "latin-1"):
        try:
            return raw.decode(candidate)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx_lines(raw: bytes) -> list:
    lines = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        if "word/document.xml" in zf.namelist():
            xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            for p in root.iter():
                if p.tag.endswith("}p"):
                    texts = [node.text for node in p.iter() if node.tag.endswith("}t") and node.text]
                    joined = "".join(texts).strip()
                    if len(joined) > 2:
                        lines.append(joined)
    return lines


def _extract_json_lines(text: str) -> list:
    data = json.loads(text)
    rows = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                rows.append(item)
            elif str(item).strip():
                rows.append({"Обращение": str(item).strip()})
    elif isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val
        rows.append(data)
    return rows


def parse_any_uploaded_file(uploaded_file, default_role: str) -> pd.DataFrame:
    name = uploaded_file.name
    low = name.lower()
    raw = uploaded_file.getvalue()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    df = None
    try:
        if low.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(raw))
        elif low.endswith(".csv") or low.endswith(".tsv"):
            text = _decode_bytes(raw)
            first_lines = "\n".join(text.splitlines()[:5])
            sep = "\t" if low.endswith(".tsv") else (";" if first_lines.count(";") >= first_lines.count(",") else ",")
            if first_lines.count("\t") > max(first_lines.count(";"), first_lines.count(",")):
                sep = "\t"
            df = pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines="skip")
        elif low.endswith(".docx"):
            lines = _extract_docx_lines(raw)
            df = pd.DataFrame({"Обращение": lines or [f"Документ Word без текстовых абзацев ({name})"]})
        elif low.endswith(".json"):
            rows = _extract_json_lines(_decode_bytes(raw))
            df = pd.DataFrame(rows) if rows else pd.DataFrame({"Обращение": [f"JSON-файл ({name})"]})
        elif low.endswith((".txt", ".log", ".md", ".xml", ".html", ".htm")):
            text = _decode_bytes(raw)
            if low.endswith((".html", ".htm", ".xml")):
                text = re.sub(r"<[^>]+>", " ", text)
            lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 2]
            df = pd.DataFrame({"Обращение": lines or [f"Текстовый файл ({name})"]})
        elif low.endswith(".pdf"):
            extracted = []
            try:
                import pypdf
                reader = pypdf.PdfReader(io.BytesIO(raw))
                for page in reader.pages:
                    ptxt = (page.extract_text() or "").strip()
                    if ptxt:
                        extracted.extend([ln.strip() for ln in ptxt.splitlines() if len(ln.strip()) > 4])
            except Exception:
                pass
            if not extracted:
                extracted = [f"Прикреплённый PDF-документ: {name} ({max(1, len(raw) // 1024)} КБ)"]
            df = pd.DataFrame({"Обращение": extracted})
        elif low.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")):
            df = pd.DataFrame({"Обращение": [f"Фотофиксация инцидента ({name}, {max(1, len(raw) // 1024)} КБ)"]})
        else:
            # Любой другой формат — пробуем прочитать как текст, иначе регистрируем как вложение
            sample = raw[:4096]
            if b"\x00" not in sample:
                text = _decode_bytes(raw)
                lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 2]
                if lines:
                    df = pd.DataFrame({"Обращение": lines})
            if df is None:
                df = pd.DataFrame({"Обращение": [f"Вложение произвольного формата: {name} ({max(1, len(raw) // 1024)} КБ)"]})
    except Exception:
        df = pd.DataFrame({"Обращение": [f"Вложение принято к рассмотрению: {name} ({max(1, len(raw) // 1024)} КБ)"]})

    if df is None or df.empty:
        df = pd.DataFrame({"Обращение": [f"Пустой файл или вложение: {name}"]})

    tcol = detect_text_column(df)
    if tcol != "Обращение":
        df["Обращение"] = df[tcol].astype(str)

    if "Дата" not in df.columns:
        df["Дата"] = now_str
    if "Роль" not in df.columns:
        df["Роль"] = default_role
    df["Источник"] = f"Файл: {name}"
    if "Статус" not in df.columns:
        df["Статус"] = "Новый"
    df["ticket_id"] = np.nan
    return df


def load_multiple_files(files_list, default_role: str):
    frames = []
    loaded_names = []
    seen = set()
    for f in files_list:
        key = (f.name, getattr(f, "size", len(f.getvalue())))
        if key in seen:
            continue
        seen.add(key)
        frames.append(parse_any_uploaded_file(f, default_role))
        loaded_names.append(f.name)
    combined = pd.concat(frames, ignore_index=True) if frames else None
    return combined, loaded_names


# --- 4. Генератор служебной записки (.docx) ---
def build_memo_docx(dept: str, cluster_name: str, priority: str, sla: str, risk_max: int, locations: list, quotes: list) -> bytes:
    today_str = datetime.datetime.now().strftime("%d.%m.%Y")
    memo_num = datetime.datetime.now().strftime("%H%M")
    dept_dative = {
        "Служба безопасности и ЧС / АХЧ": "Руководителю Службы безопасности, ЧС и АХЧ",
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
        f"с фиксацией статуса исполнения в системе UniPulse.",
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


# --- 5. Автономный фоновый ВК-бот — ТОЛЬКО ТЕХПОДДЕРЖКА (24/7) ---
def get_vk_token() -> str:
    try:
        t = st.secrets.get("VK_GROUP_TOKEN", "")
        if t:
            return t
    except Exception:
        pass
    return os.environ.get("VK_GROUP_TOKEN", "")


def _make_vk_support_keyboard():
    return json.dumps({
        "one_time": False,
        "buttons": [
            [
                {"action": {"type": "text", "label": "Как подать обращение?"}, "color": "primary"},
                {"action": {"type": "text", "label": "Какие файлы подходят?"}, "color": "secondary"},
            ],
            [
                {"action": {"type": "text", "label": "Не открывается сайт"}, "color": "secondary"},
                {"action": {"type": "text", "label": "Связаться с оператором"}, "color": "positive"},
            ],
        ],
    }, ensure_ascii=False)


def _vk_support_bot_loop(token: str):
    kb = _make_vk_support_keyboard()
    while True:
        try:
            vk_session = vk_api.VkApi(token=token)
            vk = vk_session.get_api()
            longpoll = VkBotLongPoll(vk_session, GROUP_ID)
            for event in longpoll.listen():
                if event.type == VkBotEventType.MESSAGE_NEW:
                    msg = event.obj.message
                    user_id = msg["from_id"]
                    low = msg.get("text", "").strip().lower()
                    if not low:
                        continue

                    if "подать обращение" in low or "куда писать" in low:
                        reply = (
                            "Подача обращений и сигналов ЧС выполняется напрямую на платформе UniPulse:\n"
                            "https://unipulsetensor.streamlit.app\n"
                            "Выберите ваш статус (Студент, Преподаватель или Сотрудник) и напишите сообщение "
                            "или прикрепите файлы в нижнюю строку ввода."
                        )
                    elif "файлы" in low or "формат" in low or "загруз" in low:
                        reply = (
                            "Веб-платформа UniPulse принимает любые файлы: CSV, Excel (.xlsx/.xls), Word (.docx), "
                            "TXT, JSON, PDF и фотофиксацию — по одному или сразу несколько."
                        )
                    elif "не открывается" in low or "сайт" in low:
                        reply = (
                            "Актуальный адрес UniPulse (ЧГУ им. А.А. Кадырова): https://unipulsetensor.streamlit.app\n"
                            "Если сервер находился в спящем режиме, подождите 15–20 секунд до его запуска."
                        )
                    elif "оператор" in low or "менеджер" in low or "помощ" in low:
                        reply = (
                            "Запрос передан специалисту техподдержки LoneTensor_support. "
                            "Опишите технический вопрос по работе сайта — оператор ответит в этом чате."
                        )
                    else:
                        reply = (
                            "Здравствуйте! Это официальная линия технической поддержки UniPulse × LoneTensor "
                            "(ЧГУ им. А.А. Кадырова).\n"
                            "Выберите нужную кнопку ниже или задайте вопрос по работе платформы — "
                            "при необходимости к диалогу подключится оператор."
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
def start_vk_support_bot():
    token = get_vk_token()
    if not token:
        return False
    t = threading.Thread(target=_vk_support_bot_loop, args=(token,), daemon=True)
    t.start()
    return True


vk_bot_active = start_vk_support_bot()

# --- 6. Современные стили интерфейса LoneTensor ---
render_css("""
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
    padding: 1.5rem 2.25rem 5.5rem 2.25rem !important;
    max-width: 1440px !important;
}

section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

/* Поля ввода */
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

/* Чекбоксы ролей при входе — 3 чётких квадратных плитки */
[data-testid="stCheckbox"] {
    background-color: #111726;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 10px;
    padding: 10px 12px;
    transition: border-color 160ms var(--ease), background-color 160ms var(--ease);
}
[data-testid="stCheckbox"]:hover {
    border-color: var(--cyan);
    background-color: #161F33;
}
[data-testid="stCheckbox"] label p {
    color: #F8FAFC !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
}

/* Нижняя строка ввода как в чате (st.chat_input) */
[data-testid="stBottom"], [data-testid="stBottom"] > div {
    background: linear-gradient(180deg, rgba(7, 9, 15, 0) 0%, #07090F 30%) !important;
}
[data-testid="stChatInput"] {
    background-color: #111726 !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45) !important;
}
[data-testid="stChatInput"] textarea {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
    caret-color: #38BDF8 !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
}

ul[data-baseweb="menu"] {
    background-color: #131929 !important;
    border: 1px solid var(--border-accent) !important;
    border-radius: 10px !important;
}
ul[data-baseweb="menu"] li { color: #F8FAFC !important; }
ul[data-baseweb="menu"] li:hover { background-color: #1E293B !important; }

[data-testid="stAlert"] {
    background-color: rgba(239, 68, 68, 0.12) !important;
    border: 1px solid rgba(239, 68, 68, 0.4) !important;
    border-radius: 10px !important;
}
[data-testid="stAlert"] * { color: #FCA5A5 !important; }

[data-testid="stFileUploader"] section {
    background-color: #111726 !important;
    border: 1px dashed rgba(56, 189, 248, 0.35) !important;
    border-radius: 12px !important;
    padding: 14px !important;
}
[data-testid="stFileUploader"] section * { color: #CBD5E1 !important; }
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
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { opacity: 0.92 !important; }
button[kind="primary"]:active, [data-testid="stBaseButton-primary"]:active { transform: scale(0.97) !important; }
button[kind="primary"] *, [data-testid="stBaseButton-primary"] * { color: #FFFFFF !important; }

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
button[kind="secondary"]:active, [data-testid="stBaseButton-secondary"]:active { transform: scale(0.97) !important; }
button[kind="secondary"] *, [data-testid="stBaseButton-secondary"] *, a[data-testid="stBaseLinkButton-secondary"] * { color: #F8FAFC !important; }

.login-box {
    background: linear-gradient(180deg, #111726 0%, #0C101B 100%);
    border: 1px solid var(--border-subtle);
    border-top: 1px solid var(--border-accent);
    border-radius: 16px;
    padding: 26px;
    margin-bottom: 16px;
}
.brand-row { display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }
.brand-title { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; color: #F8FAFC; }
.brand-title span { color: #38BDF8; }
.brand-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 2px 8px;
    border-radius: 999px;
    margin-left: auto;
}
.login-h1 { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; color: #F8FAFC; margin: 0 0 6px 0; }
.login-sub { font-size: 13.5px; color: #94A3B8; line-height: 1.5; margin: 0; }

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
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.2) 0%, rgba(127, 29, 29, 0.16) 100%);
    border: 1px solid rgba(239, 68, 68, 0.5);
    border-left: 4px solid #EF4444;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 16px;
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

.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }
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

.chat-reply-card {
    background: #111726;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-left: 3px solid #38BDF8;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 16px;
    font-size: 13.5px;
    color: #E2E8F0;
}

.memo-preview {
    background: #0B0F1A;
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 20px;
    font-size: 13px;
    color: #CBD5E1;
    line-height: 1.55;
}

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
""")

WOLF_SVG = (
    '<svg width="34" height="34" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">'
    '<defs><linearGradient id="ltGrad" x1="8" y1="8" x2="56" y2="56" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#38BDF8"/><stop offset="100%" stop-color="#818CF8"/></linearGradient></defs>'
    '<polygon points="14,10 24,22 40,22 50,10 54,32 44,50 32,56 20,50 10,32" stroke="url(#ltGrad)" stroke-width="2.5" fill="rgba(56,189,248,0.08)"/>'
    '<polyline points="24,22 32,34 40,22" stroke="url(#ltGrad)" stroke-width="2" fill="none"/>'
    '<polyline points="10,32 24,36 32,56 40,36 54,32" stroke="url(#ltGrad)" stroke-width="1.8" fill="none"/>'
    '<circle cx="24" cy="30" r="2.2" fill="#38BDF8"/><circle cx="40" cy="30" r="2.2" fill="#818CF8"/></svg>'
)

# --- 7. Авторизация с 3 квадратиками (Студент / Преподаватель / Сотрудник) ---
USERS = {
    "admin": "lonetensor2026",
    "chgu": "chgu2026",
}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
    st.session_state.user_login = ""
    st.session_state.user_category = "Студент"
if "show_inline_uploader" not in st.session_state:
    st.session_state.show_inline_uploader = False
if "cluster_statuses" not in st.session_state:
    st.session_state.cluster_statuses = {}
if "last_chat_feedback" not in st.session_state:
    st.session_state.last_chat_feedback = None


def render_login():
    _, col, _ = st.columns([1.05, 1.2, 1.05])
    with col:
        render_html("<div style='height: 36px;'></div>")
        render_html(f"""
        <div class="login-box">
            <div class="brand-row">
                {WOLF_SVG}
                <div>
                    <div class="brand-title">Lone<span>Tensor</span> · UniPulse</div>
                    <div style="font-size: 12px; color: #94A3B8;">ЧГУ им. А.А. Кадырова</div>
                </div>
                <span class="brand-badge">ЧС & АНАЛИТИКА</span>
            </div>
            <h1 class="login-h1">Вход в платформу UniPulse</h1>
            <p class="login-sub">
                Единый контур приёма обращений, детекции ЧС, защиты ПДн (152-ФЗ) и маршрутизации по службам университета.
            </p>
        </div>
        """)

        render_html("<div style='font-size: 13px; font-weight: 500; color: #CBD5E1; margin-bottom: 8px;'>Укажите ваш статус в университете:</div>")
        r1, r2, r3 = st.columns(3)
        with r1:
            is_student = st.checkbox("Студент", key="role_student")
        with r2:
            is_teacher = st.checkbox("Преподаватель", key="role_teacher")
        with r3:
            is_staff = st.checkbox("Сотрудник", key="role_staff")

        selected_roles = []
        if is_student:
            selected_roles.append("Студент")
        if is_teacher:
            selected_roles.append("Преподаватель")
        if is_staff:
            selected_roles.append("Сотрудник")

        render_html("<div style='height: 10px;'></div>")
        login = st.text_input("Идентификатор пользователя", placeholder="admin", key="login_user")
        password = st.text_input("Ключ доступа", type="password", placeholder="Введите пароль или нажмите «Демо-доступ»", key="login_pass")
        render_html("<div style='height: 8px;'></div>")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Войти", use_container_width=True, type="primary", key="btn_login"):
                if not selected_roles:
                    st.error("Поставьте галочку хотя бы в одном квадрате: Студент, Преподаватель или Сотрудник.")
                elif login.strip() in USERS and USERS[login.strip()] == password.strip():
                    st.session_state.authenticated = True
                    st.session_state.user_login = login.strip()
                    st.session_state.user_category = " / ".join(selected_roles)
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль. Введите admin / lonetensor2026 или нажмите «Демо-доступ».")
        with c2:
            if st.button("Демо-доступ", use_container_width=True, key="btn_demo"):
                st.session_state.authenticated = True
                st.session_state.user_login = "demo"
                st.session_state.user_category = " / ".join(selected_roles) if selected_roles else "Студент"
                st.rerun()

        render_html(
            "<div style='margin-top: 18px; font-size: 13px; color: #94A3B8; text-align: center;'>"
            "Техническая поддержка ВКонтакте (24/7): "
            "<a href='https://vk.com/im?sel=-244147010' target='_blank' "
            "style='color: #38BDF8; text-decoration: none; font-weight: 500;'>LoneTensor_support →</a></div>"
        )


if not st.session_state.authenticated:
    render_login()
    st.stop()


# --- 8. Базовый демо-набор и аналитический движок ---
def get_demo_data() -> pd.DataFrame:
    samples = [
        ("2026-12-01", "Студент", "Корпус Г", "В аудитории Г-304 не работает проектор и нет кабеля HDMI, срывается лекция. Тел: +7 927 111-22-33"),
        ("2026-12-01", "Преподаватель", "Корпус Г", "Снова сломан проектор в Г-304, экран мигает и выключается каждые 5 минут."),
        ("2026-12-02", "Студент", "Общежитие №3", "В общежитии 3 на 4 этаже второй день нет горячей воды, из крана идёт ржавая."),
        ("2026-12-02", "Студент", "Общежитие №3", "Когда включат горячую воду в 3 общежитии? Невозможно помыться, батареи еле тёплые."),
        ("2026-12-03", "Студент", "Корпус А", "Не ловит университетский Wi-Fi EduNet в главном корпусе на 2 этаже, постоянно выкидывает."),
        ("2026-12-03", "Преподаватель", "Корпус А", "Очень слабый интернет и обрывы Wi-Fi в корпусе А возле библиотеки, невозможно открыть портал."),
        ("2026-12-04", "Студент", "Деканат ИВТ", "Не могу заказать справку об обучении в личном кабинете, выдаёт ошибку 500. Иванов Иван Иванович"),
        ("2026-12-04", "Студент", "Деканат ИВТ", "Личный кабинет студента зависает при подаче заявления на матпомощь, ошибка сервера."),
        ("2026-12-05", "Сотрудник", "Корпус И", "В столовой корпуса И огромные очереди на кассе, терминал оплаты картой зависает."),
        ("2026-12-06", "Преподаватель", "Корпус Г", "В Г-210 искрит розетка у доски и пахнет проводкой, опасно проводить пару."),
        ("2026-12-07", "Студент", "Общежитие №3", "Пропало отопление в правом крыле общежития №3 и до сих пор перебои с горячей водой."),
        ("2026-12-08", "Студент", "Корпус А", "Wi-Fi в корпусе А опять не подключается, авторизация не проходит."),
    ]
    df = pd.DataFrame(samples, columns=["Дата", "Роль", "Локация", "Обращение"])
    df["Источник"] = "База ЧГУ"
    df["Статус"] = "Новый"
    df["ticket_id"] = np.nan
    return df


def analyze_incidents(df: pd.DataFrame, text_col: str, n_clusters: int) -> pd.DataFrame:
    work = df.copy()
    work["Обращение (обезличено)"] = work[text_col].astype(str).apply(sanitize_pii)
    work = work[work["Обращение (обезличено)"].str.len() > 2].reset_index(drop=True)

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

    for idx, row in work.iterrows():
        if pd.isna(row.get("ticket_id")) and row["Кластер"] in st.session_state.cluster_statuses:
            work.at[idx, "Статус"] = st.session_state.cluster_statuses[row["Кластер"]]

    return work.drop(columns=["cluster_id"])


# --- 9. Обработка нижней чат-строки (принимает любой текст + любые файлы) ---
chat_sig = inspect.signature(st.chat_input)
if "accept_file" in chat_sig.parameters:
    chat_payload = st.chat_input(
        "Опишите проблему, ЧС или прикрепите любые файлы (CSV, Excel, Word, PDF, TXT, фото)...",
        accept_file="multiple",
    )
else:
    chat_payload = st.chat_input("Опишите проблему или ЧС (корпус, аудитория, суть ситуации)...")

if chat_payload:
    user_text = ""
    attached_files = []
    if isinstance(chat_payload, str):
        user_text = chat_payload.strip()
    else:
        user_text = (getattr(chat_payload, "text", "") or "").strip()
        attached_files = list(getattr(chat_payload, "files", []) or [])

    added_ids = []
    added_summary = []

    if user_text:
        file_note = ""
        if attached_files:
            file_note = f" [Прикреплено файлов: {len(attached_files)} — {', '.join(f.name for f in attached_files)}]"
        tid = save_site_incident(
            st.session_state.user_category,
            user_text + file_note,
            source="Чат-строка сайта",
        )
        added_ids.append(tid)
        clean_t = sanitize_pii(user_text)
        loc = extract_location(clean_t)
        dept = route_department(clean_t)
        sc, pr, sl = calc_risk_and_sla(clean_t, 1)
        added_summary.append(
            f"Обращение <b>#{tid}</b> ({escape(st.session_state.user_category)}) принято → "
            f"<b>{escape(loc)}</b> · {escape(dept)} · Приоритет: <b>{escape(pr)}</b> (риск {sc}/100, SLA: {escape(sl)})"
        )

    for af in attached_files:
        parsed_df = parse_any_uploaded_file(af, st.session_state.user_category)
        cnt_rows = 0
        for _, r in parsed_df.iterrows():
            txt_row = str(r.get("Обращение", "")).strip()
            if len(txt_row) > 2:
                tid = save_site_incident(
                    st.session_state.user_category,
                    txt_row,
                    source=f"Чат-файл: {af.name}",
                    location=str(r.get("Локация", "")),
                )
                added_ids.append(tid)
                cnt_rows += 1
        added_summary.append(f"Файл <b>{escape(af.name)}</b> обработан и загружен в систему ЧС ({cnt_rows} зап.)")

    if added_summary:
        st.session_state.last_chat_feedback = "<br/>".join(added_summary)
        st.rerun()


# --- 10. Сайдбар ---
site_live_df = load_site_incidents()
live_count = len(site_live_df)

with st.sidebar:
    render_html(f"""
    <div style="display:flex; align-items:center; gap:10px; margin-bottom:6px;">
        {WOLF_SVG}
        <div>
            <div style="font-size:16px; font-weight:700; color:#F8FAFC;">UniPulse</div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:#38BDF8;">{escape(st.session_state.user_category)}</div>
        </div>
    </div>
    """)

    render_html("<div style='height:10px;'></div>")
    render_html("<div style='font-size:12px; font-weight:600; color:#94A3B8; margin-bottom:6px;'>Загрузка любых файлов (можно несколько)</div>")
    sb_uploaded = st.file_uploader(
        "Любые файлы",
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="sb_uploader",
    )

    render_html("<div style='height:10px;'></div>")
    include_site_live = st.checkbox(f"Показывать обращения из чата ({live_count})", value=True)
    only_site_live = st.checkbox("Только обращения из чата", value=False, disabled=(live_count == 0))

    render_html("<div style='height:10px;'></div>")
    render_html("<div style='font-size:12px; font-weight:600; color:#94A3B8; margin-bottom:4px;'>Количество кластеров</div>")
    n_clusters = st.slider("Кластеры", min_value=2, max_value=12, value=5, label_visibility="collapsed")

    render_html("<hr style='border-color:rgba(148,163,184,0.14); margin:16px 0;'>")
    bot_color = "#10B981" if vk_bot_active else "#EF4444"
    bot_text = "VK Support Bot: Online (24/7)" if vk_bot_active else "VK Support Bot: нет токена"
    render_html(
        f"<div style='font-family:\"JetBrains Mono\",monospace; font-size:11.5px; color:{bot_color}; margin-bottom:8px;'>● {bot_text}</div>"
    )
    st.link_button("Техподдержка ВК", "https://vk.com/im?sel=-244147010", use_container_width=True)

    if live_count > 0:
        render_html("<div style='height:6px;'></div>")
        if st.button("Очистить ленту обращений", use_container_width=True):
            clear_site_incidents()
            st.session_state.last_chat_feedback = None
            st.rerun()

    render_html("<div style='height:8px;'></div>")
    if st.button("Выйти из системы", use_container_width=True, key="btn_logout"):
        st.session_state.authenticated = False
        st.rerun()

# --- 11. Шапка экрана ---
render_html(f"""
<div class="hero-bar">
    <div class="hero-kicker">● ЧГУ ИМ. А.А. КАДЫРОВА · СТАТУС: {escape(st.session_state.user_category.upper())}</div>
    <h1 class="hero-title">Система мониторинга инцидентов и ЧС — UniPulse</h1>
    <p class="hero-desc">Приём любых сообщений и файлов в строке внизу → Санитизация ПДн (152-ФЗ) → Детектор ЧС и NER локаций → Служебные записки</p>
</div>
""")

# Подтверждение последнего сообщения из чат-строки
if st.session_state.last_chat_feedback:
    render_html(f"""
    <div class="chat-reply-card">
        <div style="font-family:'JetBrains Mono',monospace; font-size:11px; color:#38BDF8; margin-bottom:4px;">● СИСТЕМА UNIPULSE ПРИНЯЛА ДАННЫЕ</div>
        <div>{st.session_state.last_chat_feedback}</div>
    </div>
    """)

# --- Панель управления файлами ---
bar_c1, bar_c2, bar_c3 = st.columns([2.2, 1.0, 0.9])

with bar_c3:
    btn_label = "Скрыть загрузчик" if st.session_state.show_inline_uploader else "Прикрепить файлы"
    if st.button(btn_label, use_container_width=True, type="primary", key="toggle_inline_upload"):
        st.session_state.show_inline_uploader = not st.session_state.show_inline_uploader
        st.rerun()

inline_uploaded = []
if st.session_state.show_inline_uploader:
    inline_uploaded = st.file_uploader(
        "Перетащите один или несколько файлов любого формата (CSV, Excel, Word, PDF, TXT, JSON, фото)",
        accept_multiple_files=True,
        key="inline_uploader",
    )

all_uploaded = list(sb_uploaded or []) + list(inline_uploaded or [])

if only_site_live and live_count > 0:
    raw_df = site_live_df.copy()
    data_badge = f"Обращения через сайт: {live_count} зап."
else:
    if all_uploaded:
        combined_df, loaded_names = load_multiple_files(all_uploaded, st.session_state.user_category)
        if combined_df is not None and not combined_df.empty:
            base_df = combined_df
            base_label = f"Файлы ({len(loaded_names)} шт.): {len(base_df)} зап." if len(loaded_names) > 1 else f"Файл: {loaded_names[0]} ({len(base_df)} зап.)"
        else:
            base_df = get_demo_data()
            base_label = f"База ЧГУ ({len(base_df)} зап.)"
    else:
        base_df = get_demo_data()
        base_label = f"База ЧГУ им. А.А. Кадырова ({len(base_df)} зап.)"

    if include_site_live and live_count > 0:
        base_text_col = detect_text_column(base_df)
        live_aligned = site_live_df.copy()
        if base_text_col != "Обращение":
            live_aligned[base_text_col] = live_aligned["Обращение"]
        raw_df = pd.concat([live_aligned, base_df], ignore_index=True)
        data_badge = f"Чат сайта ({live_count}) + {base_label}"
    else:
        raw_df = base_df
        data_badge = base_label

with bar_c1:
    render_html(
        f"<div style='background:#111726; border:1px solid rgba(148,163,184,0.16); border-radius:10px; "
        f"padding:9px 14px; font-family:\"JetBrains Mono\",monospace; font-size:12px; color:#CBD5E1; height:40px; "
        f"display:flex; align-items:center;'>{escape(data_badge)}</div>"
    )

text_col = detect_text_column(raw_df)
selectable_cols = [c for c in raw_df.columns if c not in ("Источник", "Статус", "Роль", "ticket_id")]
with bar_c2:
    if len(selectable_cols) > 1:
        text_col = st.selectbox(
            "Колонка текста",
            selectable_cols,
            index=selectable_cols.index(text_col) if text_col in selectable_cols else 0,
            label_visibility="collapsed",
        )

render_html("<div style='height:12px;'></div>")
result_df = analyze_incidents(raw_df, text_col, n_clusters)

# --- 12. Детектор ЧС на самом сайте ---
emergencies = result_df[result_df["Приоритет"] == "Критический (ЧС)"]
if not emergencies.empty:
    top_em = emergencies.iloc[0]
    em_role = str(top_em.get("Роль", "Пользователь"))
    render_html(f"""
    <div class="emergency-banner">
        <div>
            <div class="em-title">⚠️ СИСТЕМА ЧС: ОБНАРУЖЕН КРИТИЧЕСКИЙ ИНЦИДЕНТ (РИСК {top_em['Индекс риска']}/100)</div>
            <div class="em-body">
                <b>{escape(str(top_em['Локация (NER)']))}</b> ({escape(em_role)}) → {escape(str(top_em['Служба']))}:
                «{escape(str(top_em['Обращение (обезличено)'])[:140])}» · всего ЧС-сигналов: {len(emergencies)}
            </div>
        </div>
        <div class="em-sla">SLA: {escape(str(top_em['SLA']))}</div>
    </div>
    """)

# --- KPI сетка ---
total_cnt = len(result_df)
clusters_cnt = result_df["Кластер"].nunique()
crit_cnt = int(result_df["Приоритет"].isin(["Критический (ЧС)", "Высокий (системный)"]).sum())
pii_cnt = int(result_df["Обращение (обезличено)"].str.contains(r"\[ТЕЛЕФОН\]|\[EMAIL\]|\[ФИО\]").sum())
max_risk = int(result_df["Индекс риска"].max()) if total_cnt > 0 else 0

crit_tag = f"<span class='kpi-tag tag-red'>Риск {max_risk}/100</span>" if crit_cnt > 0 else "<span class='kpi-tag tag-green'>Норма</span>"

render_html(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Входящий поток</span><span class="kpi-tag tag-cyan">{live_count} из чата</span></div>
        <div class="kpi-num">{total_cnt}</div>
        <div class="kpi-sub">обращений обработано</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Системные кластеры</span><span class="kpi-tag tag-cyan">k={n_clusters}</span></div>
        <div class="kpi-num">{clusters_cnt}</div>
        <div class="kpi-sub">очагов выделено ИИ</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">ЧС и массовые сбои</span>{crit_tag}</div>
        <div class="kpi-num">{crit_cnt}</div>
        <div class="kpi-sub">требуют срочной реакции</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span class="kpi-label">Защита ПДн (152-ФЗ)</span><span class="kpi-tag tag-green">Активно</span></div>
        <div class="kpi-num">{pii_cnt}</div>
        <div class="kpi-sub">записей обезличено</div>
    </div>
</div>
""")

# --- Вкладки ---
tab_analytics, tab_heatmap, tab_actions, tab_registry = st.tabs([
    "Аналитика и маршрутизация",
    "Тепловая карта кампуса (NER)",
    "Контур ЧС и служебные записки",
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
            title=dict(text="Концентрация инцидентов и индекс ЧС", font=dict(size=15, color="#F8FAFC"), x=0),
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
            color_discrete_sequence=["#38BDF8", "#818CF8", "#EF4444", "#0284C7", "#6366F1", "#334155"],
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
    ordered_clusters = (
        result_df.groupby("Кластер")["Индекс риска"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    selected_cluster = st.selectbox("Выберите кластер для управления статусом и генерации служебной записки", ordered_clusters)
    c_df = result_df[result_df["Кластер"] == selected_cluster]

    top_dept = c_df["Служба"].mode().iloc[0]
    top_risk = int(c_df["Индекс риска"].max())
    top_prio = c_df.sort_values("Индекс риска", ascending=False)["Приоритет"].iloc[0]
    top_sla = c_df.sort_values("Индекс риска", ascending=False)["SLA"].iloc[0]
    c_locs = c_df["Локация (NER)"].unique().tolist()
    c_quotes = c_df["Обращение (обезличено)"].tolist()
    site_tids = c_df["ticket_id"].dropna().astype(int).tolist() if "ticket_id" in c_df.columns else []

    act_l, act_r = st.columns([1.0, 1.2])

    with act_l:
        st.markdown("#### Управление статусом инцидента")
        render_html(
            f"<div style='font-size:13px; color:#94A3B8; margin-bottom:12px;'>"
            f"Служба: <b style='color:#F8FAFC'>{escape(str(top_dept))}</b><br/>"
            f"Приоритет: <b style='color:#38BDF8'>{escape(str(top_prio))}</b> · Индекс риска: <b>{top_risk}/100</b> · SLA: <b>{escape(str(top_sla))}</b></div>"
        )
        new_status = st.selectbox("Статус отработки", ["Новый", "В работе", "Передано в службу ЧС", "Решено"], index=1)
        if st.button("Обновить статус кластера", type="primary", use_container_width=True):
            st.session_state.cluster_statuses[selected_cluster] = new_status
            update_site_tickets_status(site_tids, new_status)
            st.success(f"Статус кластера обновлён на «{new_status}».")

    with act_r:
        st.markdown("#### Служебная записка (ЧГУ им. А.А. Кадырова)")
        quotes_html = "".join(f"<li>{escape(str(q))}</li>" for q in c_quotes[:5])
        render_html(f"""
        <div class="memo-preview">
            <div style="text-align:right; color:#94A3B8; font-size:12px;">
                Руководителю подразделения: <b>{escape(str(top_dept))}</b><br/>
                ФГБОУ ВО «ЧГУ им. А.А. Кадырова»
            </div>
            <div style="text-align:center; font-weight:700; color:#F8FAFC; margin:12px 0 8px 0;">СЛУЖЕБНАЯ ЗАПИСКА</div>
            <div><b>Кластер:</b> {escape(str(selected_cluster))}</div>
            <div><b>Критичность:</b> {escape(str(top_prio))} · <b>Индекс риска:</b> {top_risk}/100 · <b>SLA:</b> {escape(str(top_sla))}</div>
            <div><b>Локации (NER):</b> {escape(', '.join(c_locs))}</div>
            <div style="margin-top:8px;"><b>Обезличенные сигналы (152-ФЗ):</b></div>
            <ul style="margin:4px 0 0 18px; padding:0;">{quotes_html}</ul>
        </div>
        """)
        render_html("<div style='height:10px;'></div>")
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
        export_cols = [c for c in result_df.columns if c not in ("ticket_id",)]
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
