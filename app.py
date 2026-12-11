import io
import re
import chardet
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(
    page_title="UniPulse × LoneTensor",
    page_icon="⊗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Стилизация (Dark Neon LoneTensor Core) ---
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f172a 0%, #060913 60%, #03050a 100%);
        color: #e2e8f0;
    }
    .neon-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.32);
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 0 24px rgba(56, 189, 248, 0.12);
        margin-bottom: 16px;
    }
    .neon-title {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .badge-core {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.15);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #7dd3fc;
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
    col1, col2, col3 = st.columns([1, 1.3, 1])
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="neon-card" style="text-align:center;">
            <div style="font-size:3rem; color:#38bdf8; line-height:1;">⊗</div>
            <div class="neon-title">UniPulse × LoneTensor</div>
            <div class="badge-core">LONETENSOR CORE • ИНТЕЛЛЕКТУАЛЬНЫЙ МОНИТОРИНГ ЧГУ</div>
            <p style="color:#94a3b8; margin-top:12px; font-size:0.92rem;">
                Контур раннего выявления системных инцидентов и маршрутизации обращений
            </p>
        </div>
        """, unsafe_allow_html=True)

        with st.form("login_form"):
            login = st.text_input("Логин оператора", placeholder="admin или chgu")
            password = st.text_input("Ключ доступа", type="password", placeholder="••••••••••••")
            c1, c2 = st.columns(2)
            submit = c1.form_submit_button("Войти в контур", use_container_width=True, type="primary")
            demo = c2.form_submit_button("⚡ Демо-доступ", use_container_width=True)

            if submit:
                if login.strip() in USERS and USERS[login.strip()] == password.strip():
                    st.session_state.authenticated = True
                    st.session_state.user_role = f"Оператор ({login.strip()})"
                    st.rerun()
                else:
                    st.error("Неверный логин или пароль. Подсказка: admin / lonetensor2026 или кнопка «Демо-доступ».")
            if demo:
                st.session_state.authenticated = True
                st.session_state.user_role = "Демо-режим (Эксперт)"
                st.rerun()

        st.caption("Техподдержка ВКонтакте: [LoneTensor_support](https://vk.com/im?sel=-244147010)")

if not st.session_state.authenticated:
    render_login()
    st.stop()

# --- Утилиты: Санитизация ПДн, Всеядный загрузчик, ИИ-кластеризация ---
def sanitize_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"(\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}", "[ТЕЛЕФОН СКРЫТ]", text)
    text = re.sub(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "[EMAIL СКРЫТ]", text)
    text = re.sub(r"\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+\b", "[ФИО СКРЫТО]", text)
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

    # Автоопределение разделителя CSV
    first_lines = "\n".join(text.splitlines()[:5])
    sep = ";" if first_lines.count(";") >= first_lines.count(",") else ","
    if first_lines.count("\t") > max(first_lines.count(";"), first_lines.count(",")):
        sep = "\t"
    return pd.read_csv(io.StringIO(text), sep=sep, on_bad_lines="skip")

def detect_text_column(df: pd.DataFrame) -> str:
    str_cols = [c for c in df.columns if df[c].dtype == object]
    if not str_cols:
        return df.columns[0]
    return max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())

def route_department(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ["wi-fi", "вайфай", "интернет", "портал", "кабинет", "ошибка", "проектор", "компьютер"]):
        return "Управление цифровизации и ИТ"
    if any(w in t for w in ["вода", "отоплен", "холод", "окн", "общежити", "батаре", "крыш", "ремонт"]):
        return "Административно-хозяйственная часть (АХЧ)"
    if any(w in t for w in ["справк", "деканат", "стипенд", "расписан", "зачет", "экзамен"]):
        return "Учебное управление / Деканат"
    if any(w in t for w in ["столов", "буфет", "очеред", "еда"]):
        return "Комбинат студенческого питания"
    return "Единый диспетчерский центр ЧГУ"

def analyze_incidents(df: pd.DataFrame, text_col: str, n_clusters: int) -> pd.DataFrame:
    work = df.copy()
    work["Текст (очищенный от ПДн)"] = work[text_col].astype(str).apply(sanitize_pii)
    work = work[work["Текст (очищенный от ПДн)"].str.len() > 2].reset_index(drop=True)

    texts = work["Текст (очищенный от ПДн)"].tolist()
    if len(texts) < 2:
        work["Кластер"] = "Инцидент #1"
        work["Контур реагирования"] = work["Текст (очищенный от ПДн)"].apply(route_department)
        work["Критичность"] = "Средняя"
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
        label_str = ", ".join(top_words).capitalize() if top_words else f"Группа #{cid + 1}"
        cluster_titles[cid] = f"К-{cid + 1}: {label_str}"

    work["Системный кластер"] = work["cluster_id"].map(cluster_titles)
    work["Контур реагирования"] = work["Текст (очищенный от ПДн)"].apply(route_department)

    counts = work["cluster_id"].value_counts().to_dict()
    work["Критичность"] = work["cluster_id"].map(
        lambda c: "🔴 Высокая (массовый)" if counts[c] >= 3 else ("🟡 Повышенная" if counts[c] == 2 else "🟢 Единичный")
    )
    return work.drop(columns=["cluster_id"])

# --- Сайдбар ---
with st.sidebar:
    st.markdown("### ⊗ UniPulse × LoneTensor")
    st.caption(f"Активная сессия: **{st.session_state.user_role}**")
    st.divider()

    st.markdown("#### 📂 Всеядный загрузчик")
    uploaded = st.file_uploader(
        "CSV (любая кодировка/разделитель), Excel или TXT",
        type=["csv", "xlsx", "xls", "txt"],
    )
    n_clusters = st.slider("Чувствительность группировки (кластеры)", min_value=2, max_value=12, value=5)

    st.divider()
    st.markdown("#### 📡 Поддержка 24/7")
    st.markdown("Есть вопрос или сбой? Напишите нашему боту во ВКонтакте:")
    st.link_button("Открыть чат LoneTensor_support", "https://vk.com/im?sel=-244147010", use_container_width=True)

    st.divider()
    if st.button("Выйти из системы", use_container_width=True):
        st.session_state.authenticated = False
        st.rerun()

# --- Основной экран ---
st.markdown('<div class="neon-title">⊗ UniPulse — Радар системных инцидентов</div>', unsafe_allow_html=True)
st.caption("Автоматическая очистка ПДн • Безжесткая гибридная кластеризация • Интеллектуальная маршрутизация")

if uploaded is not None:
    try:
        raw_df = load_any_file(uploaded)
        st.success(f"Файл «{uploaded.name}» успешно загружен ({len(raw_df)} строк).")
    except Exception as e:
        st.error(f"Ошибка чтения файла: {e}. Загружен резервный демо-набор.")
        raw_df = get_demo_data()
else:
    raw_df = get_demo_data()
    st.info("Загружен демонстрационный поток обращений ЧГУ. Перетащите свой CSV/XLSX/TXT в меню слева для анализа.")

text_col = detect_text_column(raw_df)
if len(raw_df.columns) > 1:
    text_col = st.selectbox("Колонка с текстом обращения (определена автоматически):", raw_df.columns, index=list(raw_df.columns).index(text_col))

result_df = analyze_incidents(raw_df, text_col, n_clusters)

# --- Метрики ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Всего сигналов", len(result_df))
m2.metric("Системных кластеров", result_df["Системный кластер"].nunique())
high_cnt = int((result_df["Критичность"].str.contains("Высокая")).sum())
m3.metric("Массовые инциденты", high_cnt)
pii_masked = int(result_df["Текст (очищенный от ПДн)"].str.contains("СКРЫТ").sum())
m4.metric("Защищено от утечки ПДн", pii_masked)

# --- Графики ---
g1, g2 = st.columns(2)
with g1:
    cluster_counts = result_df["Системный кластер"].value_counts().reset_index()
    cluster_counts.columns = ["Кластер", "Количество"]
    fig_bar = px.bar(
        cluster_counts,
        x="Количество",
        y="Кластер",
        orientation="h",
        title="Концентрация проблем по ИИ-кластерам",
        color="Количество",
        color_continuous_scale="Tealgrn",
    )
    fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=360)
    st.plotly_chart(fig_bar, use_container_width=True)

with g2:
    dept_counts = result_df["Контур реагирования"].value_counts().reset_index()
    dept_counts.columns = ["Подразделение", "Обращений"]
    fig_pie = px.pie(
        dept_counts,
        names="Подразделение",
        values="Обращений",
        hole=0.48,
        title="Автомаршрутизация по службам университета",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=360)
    st.plotly_chart(fig_pie, use_container_width=True)

# --- Реестр и выгрузка ---
st.markdown("### 📋 Реестр обработанных инцидентов (ПДн обезличены)")
st.dataframe(result_df, use_container_width=True, height=340)

csv_export = result_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="⬇ Скачать аналитический отчёт (CSV)",
    data=csv_export,
    file_name="unipulse_lonetensor_report.csv",
    mime="text/csv",
    type="primary",
)
