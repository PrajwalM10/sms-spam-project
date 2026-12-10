import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ============================================================
# Training data
# ============================================================
messages = [
    "Congratulations you have won a free prize",
    "Claim your cash reward now",
    "Win a free gift card today",
    "Urgent claim your prize by clicking this link",
    "You are selected to receive a free vacation",
    "Free entry in a weekly cash prize draw",
    "Get a special offer now call to claim",
    "You have won money claim your reward",
    "Can we meet after class today",
    "Please bring your notebook to school",
    "I will call you when I get home",
    "Are you coming to the school event",
    "Your appointment is tomorrow at ten",
    "Please send me the homework notes",
    "Thanks for helping me with the project",
    "The meeting starts at three this afternoon",
]

labels = [
    "SPAM", "SPAM", "SPAM", "SPAM",
    "SPAM", "SPAM", "SPAM", "SPAM",
    "NOT SPAM", "NOT SPAM", "NOT SPAM", "NOT SPAM",
    "NOT SPAM", "NOT SPAM", "NOT SPAM", "NOT SPAM",
]

# ============================================================
# Train model (cached so it trains only once)
# ============================================================
@st.cache_resource
def get_model():
    m = make_pipeline(TfidfVectorizer(), MultinomialNB())
    m.fit(messages, labels)
    return m

model = get_model()
vectorizer = model.named_steps["tfidfvectorizer"]
classifier = model.named_steps["multinomialnb"]
feature_names = vectorizer.get_feature_names_out()
classes = list(classifier.classes_)  # ["NOT SPAM", "SPAM"]

# ============================================================
# Session state
# ============================================================
if "history" not in st.session_state:
    st.session_state.history = []
if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""

# ============================================================
# Helper: which words influenced the prediction
# ============================================================
def get_top_contributing_words(text, n=6):
    vec = vectorizer.transform([text])
    if vec.nnz == 0:
        return []
    spam_i = classes.index("SPAM")
    ham_i = classes.index("NOT SPAM")
    log_diff = classifier.feature_log_prob_[spam_i] - classifier.feature_log_prob_[ham_i]
    scores = []
    for i in vec.nonzero()[1]:
        scores.append((feature_names[i], float(vec[0, i]) * float(log_diff[i])))
    scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return scores[:n]

# ============================================================
# Styles
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background:
        radial-gradient(circle at 15% 20%, #e6f0ff 0%, transparent 45%),
        radial-gradient(circle at 85% 80%, #e6fff5 0%, transparent 45%),
        linear-gradient(135deg, #f5f8ff 0%, #ffffff 100%);
}
.block-container { max-width: 880px; padding-top: 2rem; padding-bottom: 3rem; }

.hero {
    background: linear-gradient(120deg, #0f1f3d 0%, #1f4d9a 55%, #2b7ad1 100%);
    padding: 2.2rem 2rem;
    border-radius: 24px;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 18px 40px rgba(20, 40, 80, 0.25);
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(255,255,255,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 { color: white; margin: 0 0 0.35rem 0; font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; }
.hero p  { color: #d5e6ff; font-size: 1.02rem; margin: 0; }

.panel {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(8px);
    padding: 1.5rem 1.5rem 1.2rem;
    border: 1px solid #e3eaf5;
    border-radius: 20px;
    box-shadow: 0 10px 30px rgba(25, 45, 85, 0.08);
    margin-bottom: 1.25rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.panel:hover { box-shadow: 0 16px 40px rgba(25, 45, 85, 0.12); }

.result-card {
    border-radius: 18px;
    padding: 1.4rem 1.5rem;
    margin: 0.4rem 0 0.5rem;
    display: flex; align-items: center; gap: 1.1rem;
    border-left: 6px solid;
    animation: fadeIn 0.35s ease;
}
.result-card.spam { background: linear-gradient(90deg, #fff1f2 0%, #ffe4e6 100%); border-left-color: #e11d48; color: #881337; }
.result-card.ham  { background: linear-gradient(90deg, #effcf5 0%, #dcfce7 100%); border-left-color: #16a34a; color: #14532d; }
.result-card .icon { font-size: 2.2rem; line-height: 1; }
.result-card .title { font-size: 1.25rem; font-weight: 800; margin: 0 0 0.15rem 0; }
.result-card .subtitle { font-size: 0.92rem; margin: 0; opacity: 0.85; }

.conf-row { display: flex; align-items: center; gap: 0.8rem; margin: 0.35rem 0; font-size: 0.92rem; }
.conf-label { width: 90px; font-weight: 600; color: #334155; }
.conf-track { flex: 1; background: #eef2f7; height: 12px; border-radius: 999px; overflow: hidden; }
.conf-fill { height: 100%; border-radius: 999px; transition: width 0.6s ease; }
.conf-fill.spam { background: linear-gradient(90deg, #fb7185, #e11d48); }
.conf-fill.ham  { background: linear-gradient(90deg, #34d399, #16a34a); }
.conf-value { width: 55px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; color: #475569; }

.chip { display: inline-block; padding: 0.32rem 0.8rem; border-radius: 999px; font-size: 0.86rem; font-weight: 500; margin: 0.15rem 0.25rem 0.15rem 0; }
.chip.spam { background: #ffe4e6; color: #9f1239; border: 1px solid #fecdd3; }
.chip.ham  { background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }

div.stButton > button { border-radius: 12px; min-height: 2.7rem; font-weight: 600; border: 1px solid #d7e0ec; transition: all 0.18s ease; }
div.stButton > button:hover { transform: translateY(-1px); box-shadow: 0 8px 18px rgba(25, 45, 85, 0.12); }

.stat-card { background: white; border: 1px solid #e3eaf5; border-radius: 16px; padding: 1rem 1.1rem; text-align: center; box-shadow: 0 6px 16px rgba(25, 45, 85, 0.06); }
.stat-value { font-size: 1.6rem; font-weight: 800; color: #1f4d9a; margin: 0; }
.stat-label { font-size: 0.82rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; margin: 0.2rem 0 0; }

.hist-item { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; padding: 0.6rem 0.85rem; border-radius: 12px; background: #f8fafc; border: 1px solid #e5eaf3; margin-bottom: 0.5rem; font-size: 0.9rem; }
.hist-item .txt { flex: 1; color: #334155; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.badge { padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em; }
.badge.spam { background: #ffe4e6; color: #be123c; }
.badge.ham  { background: #dcfce7; color: #15803d; }

@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("### 🛡️ SMS Spam Detector")
    st.caption("Mini Project · Classroom Prototype")
    st.markdown("---")

    total = len(st.session_state.history)
    spam_ct = sum(1 for h in st.session_state.history if h["label"] == "SPAM")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="stat-card"><p class="stat-value">{total}</p><p class="stat-label">Checked</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><p class="stat-value">{spam_ct}</p><p class="stat-label">Spam</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("**Model**")
    st.caption("Multinomial Naive Bayes + TF-IDF")
    st.markdown("**Dataset**")
    st.caption(f"{len(messages)} labeled example messages")
    st.markdown("---")

    if st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.rerun()

    st.caption("⚠️ Small training set — predictions can be wrong.")

# ============================================================
# Hero
# ============================================================
st.markdown("""
<div class="hero">
    <h1>🛡️ SMS Spam Detector</h1>
    <p>Paste a text message and get an instant spam prediction with confidence score.</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# Tabs
# ============================================================
tab_detect, tab_insights, tab_about = st.tabs(["🔍 Detector", "📊 Insights", "ℹ️ How it works"])

# ---------------- Detector ----------------
with tab_detect:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Try an example")

    e1, e2, e3 = st.columns(3)
    with e1:
        if st.button("✉️ Spam example", use_container_width=True):
            st.session_state.sms_input = "Congratulations! You have won a free cash prize. Claim now by clicking this link."
    with e2:
        if st.button("💬 Normal example", use_container_width=True):
            st.session_state.sms_input = "Hi, I will meet you after class today."
    with e3:
        if st.button("📞 Appointment", use_container_width=True):
            st.session_state.sms_input = "Your appointment is tomorrow at ten in the morning."

    st.write("")
    sms = st.text_area(
        "Message to check",
        key="sms_input",
        height=140,
        placeholder="Type or paste an SMS message here...",
    )
    check = st.button("🔍 Check message", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if check:
        if not sms.strip():
            st.warning("Type a message first, then click Check message.")
        else:
            prediction = model.predict([sms])[0]
            proba = model.predict_proba([sms])[0]
            spam_prob = float(proba[classes.index("SPAM")])
            ham_prob = float(proba[classes.index("NOT SPAM")])

            st.session_state.history.insert(0, {
                "text": sms.strip(),
                "label": prediction,
                "spam_prob": spam_prob,
            })
            st.session_state.history = st.session_state.history[:8]

            if prediction == "SPAM":
                st.markdown("""
                <div class="result-card spam">
                    <div class="icon">🚩</div>
                    <div>
                        <p class="title">SPAM detected</p>
                        <p class="subtitle">Treat unexpected offers and links with caution.</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-card ham">
                    <div class="icon">✅</div>
                    <div>
                        <p class="title">NOT SPAM</p>
                        <p class="subtitle">The model did not identify this message as spam.</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="panel" style="margin-top:1rem;">
                <p style="margin:0 0 0.6rem 0;font-weight:700;color:#1e293b;">Confidence</p>
                <div class="conf-row">
                    <span class="conf-label">Spam</span>
                    <div class="conf-track"><div class="conf-fill spam" style="width:{spam_prob*100:.1f}%"></div></div>
                    <span class="conf-value">{spam_prob*100:.1f}%</span>
                </div>
                <div class="conf-row">
                    <span class="conf-label">Not spam</span>
                    <div class="conf-track"><div class="conf-fill ham" style="width:{ham_prob*100:.1f}%"></div></div>
                    <span class="conf-value">{ham_prob*100:.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            top = get_top_contributing_words(sms)
            if top:
                spam_words = [w for w, s in top if s > 0]
                ham_words  = [w for w, s in top if s < 0]
                chips = "".join(f'<span class="chip spam">{w}</span>' for w in spam_words)
                chips += "".join(f'<span class="chip ham">{w}</span>' for w in ham_words)
                if chips:
                    st.markdown(f"""
                    <div class="panel" style="margin-top:1rem;">
                        <p style="margin:0 0 0.6rem 0;font-weight:700;color:#1e293b;">Word signals</p>
                        <div>{chips}</div>
                        <p style="margin:0.7rem 0 0 0;font-size:0.85rem;color:#64748b;">
                            <span class="chip spam">spam</span> words pushed toward spam ·
                            <span class="chip ham">normal</span> words pushed away from spam
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

# ---------------- Insights ----------------
with tab_insights:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Recent checks")

    if not st.session_state.history:
        st.info("No messages checked yet. Try one in the Detector tab.")
    else:
        for h in st.session_state.history:
            badge_cls = "spam" if h["label"] == "SPAM" else "ham"
            badge_txt = "SPAM" if h["label"] == "SPAM" else "NOT SPAM"
            st.markdown(f"""
            <div class="hist-item">
                <span class="txt">{h['text']}</span>
                <span class="badge {badge_cls}">{badge_txt}</span>
            </div>
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Model info")
    st.write(f"**Classes:** {', '.join(classes)}")
    st.write(f"**Vocabulary size:** {len(feature_names)} tokens")
    st.write(f"**Training messages:** {len(messages)} ({labels.count('SPAM')} spam, {labels.count('NOT SPAM')} not spam)")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- About ----------------
with tab_about:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("How the model works")
    st.markdown("""
1. **Input** — your message is converted into numeric features using **TF-IDF**.
2. **Patterns** — a **Multinomial Naive Bayes** classifier scores the message as *SPAM* or *NOT SPAM*.
3. **Training** — the model learned word patterns from a small labeled SMS dataset.
4. **Confidence** — percentages come directly from the model, not from a fixed rule.
""")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Limitations")
    st.markdown("""
- The dataset is very small (16 messages), so predictions can be wrong.
- The model only recognizes word patterns it has seen during training.
- This is a **classroom prototype**, not a production spam filter.
""")
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")
st.caption("Classroom demonstration · Predictions can be wrong.")