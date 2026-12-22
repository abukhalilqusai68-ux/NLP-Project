import html
import time
import difflib
import streamlit as st

from engines import (
    LanguageDetector,
    ArabicGEC,
    ArabicDiacritizer,
    EnglishGEC,
    ChineseCSC,
    ChinesePinyin,
)

# ================= إعدادات الصفحة =================
st.set_page_config(
    page_title="بيان | المساعد اللغوي الذكي",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ================= تحميل المحركات (مع التخزين المؤقت) =================
@st.cache_resource
def load_lang_detector():
    return LanguageDetector()

@st.cache_resource
def load_ar_gec():
    return ArabicGEC()

@st.cache_resource
def load_ar_diac():
    return ArabicDiacritizer()

@st.cache_resource
def load_en_gec():
    return EnglishGEC()

@st.cache_resource
def load_zh_csc():
    return ChineseCSC()

@st.cache_resource
def load_zh_pinyin():
    return ChinesePinyin()


# ================= أمثلة سريعة للتجربة =================
SAMPLES = {
    "ar": "انشاء الله سوف نذهب الى الجامعه غدا فى الصباح لتقديم مشروع الذكاء الاصطناعى الذي عملنا عليه طوال الفصل، لاكننا نتمنا ان ينال اعجاب الجميع.",
    "en": "Artificial inteligence have become one of the most importent technologies today. Millions of peoples uses smart apps every day without realize how it works.",
    "zh": "我门今天去银行办业务，然后去音乐会听音乐，天气很好，我很高兴。",
}

if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""

def set_sample(text: str):
    st.session_state["input_text"] = text


# ================= دالة تلوين التعديلات (توضيح الفروقات) =================
def build_diff_html(original: str, corrected: str, lang_code: str) -> str:
    if lang_code == "zh":
        seq_a = list(original.strip())
        seq_b = list(corrected.strip())
        sep = ""
    else:
        seq_a = original.strip().split()
        seq_b = corrected.strip().split()
        sep = " "

    matcher = difflib.SequenceMatcher(None, seq_a, seq_b)
    parts = []
    changes_count = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(sep.join(seq_b[j1:j2])))
        elif tag == "replace":
            changes_count += 1
            old_txt = html.escape(sep.join(seq_a[i1:i2]))
            new_txt = html.escape(sep.join(seq_b[j1:j2]))
            parts.append(
                f'<span class="diff-del">{old_txt}</span> '
                f'<span class="diff-add">{new_txt}</span>'
            )
        elif tag == "delete":
            changes_count += 1
            old_txt = html.escape(sep.join(seq_a[i1:i2]))
            parts.append(f'<span class="diff-del">{old_txt}</span>')
        elif tag == "insert":
            changes_count += 1
            new_txt = html.escape(sep.join(seq_b[j1:j2]))
            parts.append(f'<span class="diff-add">{new_txt}</span>')

    return sep.join(parts), changes_count


# ================= التصميم الملون (CSS) =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Tajawal', sans-serif !important;
    direction: rtl;
    text-align: right;
}

/* خلفية متدرجة حية بألوان Aurora */
.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(99, 102, 241, 0.28), transparent 38%),
        radial-gradient(circle at 88% 15%, rgba(236, 72, 153, 0.22), transparent 36%),
        radial-gradient(circle at 50% 90%, rgba(6, 182, 212, 0.20), transparent 42%),
        linear-gradient(160deg, #0b1022 0%, #111833 55%, #0d1328 100%) !important;
    color: #f8fafc !important;
}

/* إخفاء العناصر الافتراضية المزعجة ورسالة Ctrl+Enter */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
div[data-testid="InputInstructions"] { display: none !important; }
div[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1260px !important;
}

/* الهيدر الرئيسي الملون */
.hero-box {
    background: linear-gradient(125deg, #4f46e5 0%, #7c3aed 48%, #ec4899 100%);
    border-radius: 22px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.6rem;
    box-shadow: 0 18px 40px rgba(79, 70, 229, 0.30);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    border: 1px solid rgba(255, 255, 255, 0.18);
}

.hero-brand {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}

.hero-logo {
    width: 52px;
    height: 52px;
    border-radius: 16px;
    background: rgba(255, 255, 255, 0.20);
    backdrop-filter: blur(8px);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.7rem;
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.28);
}

.hero-title {
    margin: 0;
    font-size: 2rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.15;
}

.hero-sub {
    margin: 0.2rem 0 0 0;
    font-size: 0.98rem;
    color: rgba(255, 255, 255, 0.90);
    font-weight: 500;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.hero-pill {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #ffffff;
    padding: 0.35rem 0.85rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 700;
    backdrop-filter: blur(6px);
}

/* عناوين البطاقات */
.panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.7rem;
    gap: 0.6rem;
    flex-wrap: wrap;
}

.panel-title {
    font-size: 1.15rem;
    font-weight: 800;
    color: #e2e8f0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

/* صندوق النص */
.stTextArea textarea {
    background: rgba(15, 23, 42, 0.78) !important;
    color: #f8fafc !important;
    border: 1.5px solid rgba(139, 92, 246, 0.38) !important;
    border-radius: 16px !important;
    padding: 1rem 1.1rem !important;
    font-size: 1.06rem !important;
    line-height: 1.8 !important;
    font-family: 'Tajawal', sans-serif !important;
    transition: all 0.2s ease;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
}

.stTextArea textarea:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.22) !important;
}

.stTextArea textarea::placeholder {
    color: #94a3b8 !important;
}

/* بطاقة خيارات المعالجة */
.options-card {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 0.85rem 1.1rem 0.35rem 1.1rem;
    margin: 0.75rem 0 1rem 0;
}

.options-label {
    font-size: 0.88rem;
    font-weight: 700;
    color: #38bdf8;
    margin-bottom: 0.35rem;
}

/* Checkbox styling */
.stCheckbox label {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
}

/* زر المعالجة الرئيسي */
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #06b6d4 0%, #6366f1 50%, #ec4899 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.75rem 1.4rem !important;
    font-size: 1.1rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.2px;
    box-shadow: 0 10px 26px rgba(99, 102, 241, 0.38) !important;
    transition: transform 0.15s ease, box-shadow 0.2s ease !important;
}

div[data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 32px rgba(236, 72, 153, 0.45) !important;
}

/* أزرار الأمثلة السريعة */
.stButton button {
    background: rgba(30, 41, 59, 0.70) !important;
    color: #cbd5e1 !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    border-radius: 10px !important;
    font-size: 0.83rem !important;
    font-weight: 700 !important;
    padding: 0.32rem 0.6rem !important;
    transition: all 0.18s ease !important;
}

.stButton button:hover {
    background: rgba(99, 102, 241, 0.28) !important;
    border-color: #818cf8 !important;
    color: #ffffff !important;
}

/* شارة كشف اللغة المصغّرة */
.lang-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    border: 1px solid rgba(255, 255, 255, 0.18);
}

.lang-ar { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.45); }
.lang-en { background: rgba(59, 130, 246, 0.20); color: #93c5fd; border-color: rgba(59, 130, 246, 0.45); }
.lang-zh { background: rgba(245, 158, 11, 0.20); color: #fcd34d; border-color: rgba(245, 158, 11, 0.45); }

.lang-conf {
    opacity: 0.85;
    font-size: 0.76rem;
    padding-right: 0.35rem;
    border-right: 1px solid currentColor;
}

/* بطاقة النتيجة */
.result-card {
    background: rgba(15, 23, 42, 0.82);
    border: 1.5px solid rgba(56, 189, 248, 0.32);
    border-radius: 18px;
    padding: 1.25rem 1.35rem;
    font-size: 1.15rem;
    line-height: 2.05;
    color: #f8fafc;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
    margin-bottom: 0.85rem;
    white-space: pre-wrap;
    word-wrap: break-word;
}

.result-pinyin {
    background: rgba(245, 158, 11, 0.10);
    border: 1.5px solid rgba(245, 158, 11, 0.38);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    color: #fef3c7;
    font-size: 1.08rem;
    line-height: 1.9;
    direction: ltr;
    text-align: left;
    margin-top: 0.5rem;
}

.pinyin-title {
    font-size: 0.88rem;
    font-weight: 700;
    color: #fbbf24;
    margin-bottom: 0.35rem;
    direction: rtl;
    text-align: right;
}

/* الحالة الفارغة قبل البدء */
.empty-state {
    background: rgba(30, 41, 59, 0.40);
    border: 1.5px dashed rgba(148, 163, 184, 0.28);
    border-radius: 18px;
    padding: 3.5rem 1.5rem;
    text-align: center;
    color: #94a3b8;
}

.empty-icon {
    font-size: 2.8rem;
    margin-bottom: 0.6rem;
}

/* تلوين التعديلات (Diff) */
.diff-del {
    background: rgba(244, 63, 94, 0.22);
    color: #fda4af;
    text-decoration: line-through;
    padding: 0.08rem 0.35rem;
    border-radius: 6px;
    margin: 0 2px;
}

.diff-add {
    background: rgba(16, 185, 129, 0.24);
    color: #6ee7b7;
    font-weight: 700;
    padding: 0.08rem 0.38rem;
    border-radius: 6px;
    margin: 0 2px;
}

/* شريط الإحصائيات السفلية */
.stats-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 0.7rem;
}

.stat-chip {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.32rem 0.75rem;
    font-size: 0.82rem;
    color: #cbd5e1;
}

/* تنسيق التبويبات */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background: rgba(30, 41, 59, 0.55);
    padding: 0.3rem;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px !important;
    color: #cbd5e1 !important;
    font-weight: 700 !important;
    padding: 0.4rem 0.9rem !important;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)

# ================= الهيدر الرئيسي =================
st.markdown("""
<div class="hero-box">
    <div class="hero-brand">
        <div class="hero-logo">✨</div>
        <div>
            <h1 class="hero-title">بيان — Bayan</h1>
            <p class="hero-sub">مساعدك الذكي لتدقيق وتنسيق النصوص العربية والإنجليزية والصينية تلقائياً</p>
        </div>
    </div>
    <div class="hero-pills">
        <span class="hero-pill">🔍 تعرّف تلقائي على اللغة</span>
        <span class="hero-pill">✍️ تدقيق إملائي ونحوي</span>
        <span class="hero-pill">✨ تشكيل عربي</span>
        <span class="hero-pill">🗣️ نطق صيني</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ================= مساحة العمل (عمودين: الإدخال + النتيجة) =================
col_input, col_output = st.columns([1, 1], gap="large")

with col_input:
    st.markdown("""
    <div class="panel-header">
        <div class="panel-title">📝 أدخل أو الصق النص هنا</div>
    </div>
    """, unsafe_allow_html=True)

    # أزرار أمثلة سريعة لتسهيل التجربة
    b1, b2, b3, b4 = st.columns([1, 1, 1, 0.8])
    with b1:
        st.button("مثال عربي", on_click=set_sample, args=(SAMPLES["ar"],), use_container_width=True)
    with b2:
        st.button("مثال إنجليزي", on_click=set_sample, args=(SAMPLES["en"],), use_container_width=True)
    with b3:
        st.button("مثال صيني", on_click=set_sample, args=(SAMPLES["zh"],), use_container_width=True)
    with b4:
        st.button("🗑️ مسح", on_click=set_sample, args=("",), use_container_width=True)

    # نموذج المعالجة بضغطة زر واحدة بدون Ctrl+Enter
    with st.form("bayan_form"):
        user_text = st.text_area(
            label="النص",
            key="input_text",
            height=240,
            label_visibility="collapsed",
            placeholder="اكتب أو الصق أي نص بالعربية أو الإنجليزية أو الصينية هنا... ثم اضغط على «بدء المعالجة»",
        )

        st.markdown('<div class="options-card"><div class="options-label">⚙️ خيارات المعالجة (تُطبَّق تلقائياً حسب لغة النص)</div>', unsafe_allow_html=True)
        opt_correct = st.checkbox("التدقيق الإملائي والنحوي", value=True, help="تصحيح الأخطاء الإملائية والقواعدية في العربية والإنجليزية والصينية")
        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            opt_diacritize = st.checkbox("إضافة التشكيل والحركات (للعربية)", value=True)
        with c_opt2:
            opt_pinyin = st.checkbox("إظهار طريقة النطق Pinyin (للصينية)", value=True)
        st.markdown('</div>', unsafe_allow_html=True)

        submitted = st.form_submit_button("✨ بدء المعالجة", use_container_width=True)

# ================= تنفيذ المعالجة وعرض النتيجة =================
with col_output:
    if submitted:
        clean_text = user_text.strip()
        if not clean_text:
            st.warning("⚠️ الرجاء كتابة أو لصق نص أولاً قبل الضغط على بدء المعالجة.")
        else:
            start_time = time.time()
            with st.spinner("جاري تحليل النص ومعالجته..."):
                detector = load_lang_detector()
                lang_code, _, conf = detector.predict(clean_text)

                lang_meta = {
                    "ar": ("العربية", "lang-ar", "rtl"),
                    "en": ("الإنجليزية", "lang-en", "ltr"),
                    "zh": ("الصينية", "lang-zh", "ltr"),
                }
                lang_ar_name, badge_cls, text_dir = lang_meta.get(lang_code, ("غير معروفة", "lang-en", "auto"))

                corrected_text = clean_text
                final_text = clean_text
                pinyin_marked = None
                pinyin_numbered = None
                did_correction = False
                did_diac = False

                if lang_code == "ar":
                    if not opt_correct and not opt_diacritize:
                        st.info("اختر خياراً واحداً على الأقل (التدقيق أو التشكيل) لمعالجة النص العربي.")
                    else:
                        if opt_correct:
                            corrected_text = load_ar_gec().correct(clean_text)
                            did_correction = True
                        final_text = corrected_text
                        if opt_diacritize:
                            final_text = load_ar_diac().diacritize(final_text)
                            did_diac = True

                elif lang_code == "en":
                    if opt_correct:
                        corrected_text = load_en_gec().correct(clean_text)
                        final_text = corrected_text
                        did_correction = True
                    else:
                        st.info("فعّل خيار «التدقيق الإملائي والنحوي» لتصحيح النص الإنجليزي.")

                elif lang_code == "zh":
                    if not opt_correct and not opt_pinyin:
                        st.info("اختر خياراً واحداً على الأقل (التدقيق أو النطق) لمعالجة النص الصيني.")
                    else:
                        if opt_correct:
                            corrected_text = load_zh_csc().correct(clean_text)
                            did_correction = True
                        final_text = corrected_text
                        if opt_pinyin:
                            pinyin_marked, pinyin_numbered = load_zh_pinyin().to_pinyin(final_text)

            elapsed = round(time.time() - start_time, 2)

            # حفظ آخر نتيجة في الجلسة لتبقى ظاهرة
            st.session_state["last_result"] = {
                "original": clean_text,
                "corrected": corrected_text,
                "final": final_text,
                "lang_code": lang_code,
                "lang_ar_name": lang_ar_name,
                "badge_cls": badge_cls,
                "text_dir": text_dir,
                "conf": conf,
                "did_correction": did_correction,
                "did_diac": did_diac,
                "pinyin_marked": pinyin_marked,
                "pinyin_numbered": pinyin_numbered,
                "elapsed": elapsed,
            }

    res = st.session_state.get("last_result")

    if not res:
        st.markdown("""
        <div class="panel-header">
            <div class="panel-title">💎 النتيجة</div>
        </div>
        <div class="empty-state">
            <div class="empty-icon">🪄</div>
            <h3 style="color:#e2e8f0; margin-bottom:0.4rem;">جاهز لمعالجة نصك</h3>
            <p style="margin:0; font-size:0.95rem;">
                الصق أي نص في الصندوق المقابل واضغط <b>«بدء المعالجة»</b>،<br>
                وسيتعرّف <b>بيان</b> على لغته تلقائياً ويعرض لك النتيجة مع توضيح التعديلات.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # رأس بطاقة النتيجة مع شارة اللغة المصغرة
        st.markdown(f"""
        <div class="panel-header">
            <div class="panel-title">💎 النتيجة</div>
            <div class="lang-badge {res['badge_cls']}">
                <span>● {res['lang_ar_name']}</span>
                <span class="lang-conf">ثقة {res['conf']}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        tab_final, tab_diff, tab_copy = st.tabs(["✨ النتيجة النهائية", "🔍 توضيح التعديلات", "📋 نسخ سريع"])

        with tab_final:
            safe_final = html.escape(res["final"])
            align = "right" if res["text_dir"] == "rtl" else "left"
            st.markdown(
                f'<div class="result-card" style="direction:{res["text_dir"]}; text-align:{align};">{safe_final}</div>',
                unsafe_allow_html=True,
            )

            # إذا كان عربي وفيه تصحيح + تشكيل، نعرض النسخة بدون تشكيل كميزة إضافية مرتبة
            if res["lang_code"] == "ar" and res["did_correction"] and res["did_diac"]:
                with st.expander("عرض النص المصحّح بدون تشكيل"):
                    st.markdown(
                        f'<div class="result-card" style="direction:rtl; text-align:right; font-size:1.05rem;">{html.escape(res["corrected"])}</div>',
                        unsafe_allow_html=True,
                    )

            # عرض النطق الصوتي للصيني
            if res["pinyin_marked"]:
                st.markdown(f"""
                <div class="result-pinyin">
                    <div class="pinyin-title">🗣️ دليل النطق الصوتي (Pinyin)</div>
                    {html.escape(res["pinyin_marked"])}
                </div>
                """, unsafe_allow_html=True)

        with tab_diff:
            if res["did_correction"]:
                diff_html, changes = build_diff_html(res["original"], res["corrected"], res["lang_code"])
                align = "right" if res["text_dir"] == "rtl" else "left"
                if changes == 0:
                    st.success("🎉 النص سليم تماماً! لم يتم العثور على أخطاء تستدعي التعديل.")
                else:
                    st.markdown(
                        '<div style="font-size:0.86rem; color:#94a3b8; margin-bottom:0.6rem;">'
                        '<span class="diff-del">النص السابق</span> &nbsp;←&nbsp; '
                        '<span class="diff-add">التصحيح المقترح</span>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="result-card" style="direction:{res["text_dir"]}; text-align:{align};">{diff_html}</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("فعّل خيار «التدقيق الإملائي والنحوي» لعرض مقارنة التعديلات.")

        with tab_copy:
            st.caption("اضغط على أيقونة النسخ في الزاوية العليا للصندوق:")
            st.code(res["final"], language=None)
            if res["pinyin_marked"]:
                st.caption("نسخ النطق الصوتي (Pinyin):")
                st.code(res["pinyin_marked"], language=None)

        # شريط إحصائيات أنيق ومختصر
        word_count = len(res["original"]) if res["lang_code"] == "zh" else len(res["original"].split())
        unit = "حرف" if res["lang_code"] == "zh" else "كلمة"
        _, changes_num = build_diff_html(res["original"], res["corrected"], res["lang_code"]) if res["did_correction"] else ("", 0)

        st.markdown(f"""
        <div class="stats-row">
            <div class="stat-chip">📄 الطول: <b>{word_count}</b> {unit}</div>
            <div class="stat-chip">🛠️ التعديلات: <b>{changes_num}</b></div>
            <div class="stat-chip">⚡ الزمن: <b>{res['elapsed']}</b> ثانية</div>
        </div>
        """, unsafe_allow_html=True)