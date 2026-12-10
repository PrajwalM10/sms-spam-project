import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import pandas as pd
import urllib.request
import io
import zipfile
import time
import imaplib
import email
from email.header import decode_header
from sqlalchemy import text
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

# ============================================================
# 1. PAGE CONFIG & DATABASE SETUP
# ============================================================
st.set_page_config(
    page_title="Aegis SMS | Intelligent Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Database connection (Using your confirmed working Supabase setup)
db_url = st.secrets["connections"]["postgresql"]["url"]
engine = create_engine(db_url, poolclass=NullPool)

def setup_database():
    with engine.connect() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS messages (
                id BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
                label TEXT NOT NULL,
                message TEXT NOT NULL
            );
        """))
        connection.commit()
        
        result = connection.execute(text("SELECT COUNT(*) FROM messages")).scalar()
        
        if result == 0:
            with st.spinner("Initializing Cloud Database..."):
                try:
                    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
                    response = urllib.request.urlopen(url)
                    with zipfile.ZipFile(io.BytesIO(response.read())) as z:
                        with z.open("SMSSpamCollection") as f:
                            df = pd.read_csv(f, sep='\t', names=['label', 'message'])
                            df['label'] = df['label'].map({'ham': 'NOT SPAM', 'spam': 'SPAM'})
                            df.to_sql('messages', engine, if_exists='append', index=False)
                except Exception as e:
                    st.error(f"Error: {e}")

setup_database()

@st.cache_resource
def get_model():
    df = pd.read_sql("SELECT label, message FROM messages", engine)
    m = make_pipeline(TfidfVectorizer(), MultinomialNB())
    m.fit(df['message'], df['label'])
    return m, len(df)

model, total_db_messages = get_model()
vectorizer = model.named_steps["tfidfvectorizer"]
classifier = model.named_steps["multinomialnb"]
feature_names = vectorizer.get_feature_names_out()
classes = list(classifier.classes_)

if "history" not in st.session_state: st.session_state.history = []
if "sms_input" not in st.session_state: st.session_state.sms_input = ""

def get_random_message(label):
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT message FROM messages WHERE label = :label ORDER BY RANDOM() LIMIT 1"),
            {"label": label}
        ).scalar()
    return result if result else "No message found."

# ============================================================
# 2. ADVANCED CSS & ANIMATIONS (Glassmorphism & Gradients)
# ============================================================
st.markdown("""
<style>
/* Import Premium Fonts */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Global Background with Animated Mesh Gradient */
.stApp {
    background-color: #0A0D14;
    background-image: 
        radial-gradient(at 0% 0%, rgba(225, 6, 0, 0.15) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(59, 130, 246, 0.1) 0px, transparent 50%);
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #E2E8F0;
}

/* Hide Default Streamlit Elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.block-container { padding-top: 2rem; max-width: 1200px; }

/* Typography */
h1, h2, h3 { color: #F8FAFC !important; font-weight: 800 !important; letter-spacing: -0.03em; }
p, span, label { color: #94A3B8; }

/* Premium Sidebar */
[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.6) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}
[data-testid="stSidebar"] h3 { font-size: 1.2rem; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 1rem;}
.stat-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px; padding: 1.2rem; text-align: center;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.stat-card:hover { transform: translateY(-2px); box-shadow: 0 10px 20px rgba(0,0,0,0.2); }
.stat-value { font-size: 1.8rem; font-weight: 800; color: #F8FAFC; margin: 0; }
.stat-value.spam { color: #FF4D4D; }
.stat-label { font-size: 0.75rem; letter-spacing: 0.1em; text-transform: uppercase; color: #64748B; margin: 0; }

/* Hero Banner */
.hero {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.4) 0%, rgba(15, 23, 42, 0.4) 100%);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-top: 2px solid #E10600;
    border-radius: 24px;
    padding: 3.5rem 3rem;
    margin-bottom: 2rem;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
    position: relative; overflow: hidden;
}
.hero h1 { font-size: 3.2rem; line-height: 1.1; margin-bottom: 1rem; }
.hero h1 span { color: #E10600; text-shadow: 0 0 20px rgba(225, 6, 0, 0.4); }
.hero p { font-size: 1.15rem; max-width: 700px; line-height: 1.7; }

/* Modern Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.5rem; background: transparent; border-bottom: 1px solid rgba(255,255,255,0.1); margin-bottom: 2rem;
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #64748B; font-size: 1rem; font-weight: 600; padding: 0.5rem 0;
    border: none; border-bottom: 2px solid transparent; transition: all 0.3s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: #F8FAFC; }
.stTabs [aria-selected="true"] { color: #E10600 !important; border-bottom: 2px solid #E10600 !important; background: transparent !important; }

/* Glassmorphism Inputs */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    background: rgba(15, 23, 42, 0.6) !important; color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 12px !important;
    padding: 1rem !important; transition: all 0.3s ease; font-size: 1rem !important;
}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: #E10600 !important; box-shadow: 0 0 0 3px rgba(225, 6, 0, 0.15) !important;
    background: rgba(15, 23, 42, 0.9) !important;
}

/* Glowing Buttons */
div.stButton > button {
    background: rgba(255, 255, 255, 0.05); color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 10px;
    font-weight: 600; padding: 0.75rem 1.5rem; transition: all 0.3s ease;
}
div.stButton > button:hover {
    background: rgba(255, 255, 255, 0.1); border-color: rgba(255, 255, 255, 0.3); transform: translateY(-2px);
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #E10600 0%, #B30000 100%) !important;
    color: #FFFFFF !important; border: none;
    box-shadow: 0 4px 15px rgba(225, 6, 0, 0.4); font-weight: 700;
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #FF1A1A 0%, #E10600 100%) !important;
    box-shadow: 0 8px 25px rgba(225, 6, 0, 0.6); transform: translateY(-2px);
}

/* Animated Result Cards */
@keyframes slideUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }
.result-card {
    padding: 2rem; border-radius: 16px; margin-top: 1.5rem; display: flex; align-items: center; gap: 1.5rem;
    animation: slideUp 0.5s cubic-bezier(0.4, 0, 0.2, 1) forwards;
    backdrop-filter: blur(10px);
}
.result-card.spam { background: rgba(225, 6, 0, 0.1); border: 1px solid rgba(225, 6, 0, 0.3); box-shadow: 0 10px 30px rgba(225, 6, 0, 0.15); }
.result-card.ham { background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.3); box-shadow: 0 10px 30px rgba(59, 130, 246, 0.15); }
.result-title { font-size: 1.5rem; font-weight: 800; margin: 0; }
.result-card.spam .result-title { color: #FF4D4D; }
.result-card.ham .result-title { color: #60A5FA; }

/* Content Panels */
.content-card {
    background: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem;
    transition: border-color 0.3s ease;
}
.content-card:hover { border-color: rgba(255, 255, 255, 0.15); }
.content-card h3 { color: #F8FAFC !important; font-size: 1.2rem; margin-bottom: 1rem; }

/* Word Chips */
.chip { font-size:0.8rem; padding:0.4rem 0.8rem; border-radius:6px; margin-right:0.5rem; margin-top:0.5rem; display:inline-block; font-weight: 600; letter-spacing: 0.02em; }
.chip.spam { background: rgba(225, 6, 0, 0.15); color: #FF4D4D; border: 1px solid rgba(225, 6, 0, 0.3); }
.chip.ham { background: rgba(59, 130, 246, 0.15); color: #60A5FA; border: 1px solid rgba(59, 130, 246, 0.3); }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("<h3>🛡️ System Core</h3>", unsafe_allow_html=True)
    st.markdown('<p style="color:#E10600;font-size:0.8rem;font-weight:700;letter-spacing:0.1em;display:flex;align-items:center;gap:8px;"><span style="display:inline-block;width:8px;height:8px;background:#E10600;border-radius:50%;box-shadow:0 0 10px #E10600;animation:pulse 2s infinite;"></span> CLOUD CONNECTED</p>', unsafe_allow_html=True)
    
    total = len(st.session_state.history)
    spam_ct = sum(1 for h in st.session_state.history if h["label"] == "SPAM")
    
    st.write("")
    c1, c2 = st.columns(2)
    with c1: st.markdown(f'<div class="stat-card"><p class="stat-value">{total}</p><p class="stat-label">Scanned</p></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="stat-card"><p class="stat-value spam">{spam_ct}</p><p class="stat-label">Threats</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("**Database Architecture**")
    st.caption("Engine: Supabase PostgreSQL")
    st.caption(f"Corpus: {total_db_messages:,} records")
    
    st.write("")
    if st.button("🗑️ Clear Session Logs", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ============================================================
# 4. MAIN CONTENT UI
# ============================================================
st.markdown("""
<div class="hero">
    <h1>Aegis <span>SMS Defense</span></h1>
    <p>An enterprise-grade Natural Language Processing pipeline designed to detect, analyze, and neutralize malicious SMS payloads and email spam in real-time.</p>
</div>
""", unsafe_allow_html=True)

tab_detect, tab_email, tab_insights, tab_about = st.tabs(["⚡ Threat Scanner", "📧 Live Email", "📊 Database", "📖 Documentation"])

# ---------------- TAB 1: SCANNER ----------------
with tab_detect:
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🎲 Pull Random Threat", use_container_width=True): st.session_state.sms_input = get_random_message("SPAM")
    with col_btn2:
        if st.button("💬 Pull Safe Message", use_container_width=True): st.session_state.sms_input = get_random_message("NOT SPAM")
            
    sms = st.text_area("MESSAGE TO ANALYZE", key="sms_input", height=120, placeholder="Paste or type a message here to test the ML model...")
    check = st.button("🚀 Initiate Scan", type="primary", use_container_width=True)
    
    if check and sms.strip():
        with st.spinner("Analyzing patterns..."):
            time.sleep(0.3)
            prediction = model.predict([sms])[0]
            proba = model.predict_proba([sms])[0]
            spam_prob = float(proba[classes.index("SPAM")])
            ham_prob = float(proba[classes.index("NOT SPAM")])
            st.session_state.history.insert(0, {"text": sms.strip(), "label": prediction})

        if prediction == "SPAM":
            st.markdown(f'<div class="result-card spam"><div style="font-size:2.5rem;">🚨</div><div><p class="result-title">Threat Detected</p><p style="margin:0; color:#CBD5E1;">This message exhibits high-risk spam characteristics.</p></div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card ham"><div style="font-size:2.5rem;">🛡️</div><div><p class="result-title">Secure (Not Spam)</p><p style="margin:0; color:#CBD5E1;">No malicious patterns detected in this message.</p></div></div>', unsafe_allow_html=True)

        # Confidence Matrix
        st.markdown(f"""
        <div class="content-card" style="margin-top:1.5rem;">
            <h3>AI Confidence Matrix</h3>
            <div style="margin-bottom:1rem;">
                <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem;">
                    <span>Spam Probability</span><span style="color:#FF4D4D;">{spam_prob*100:.1f}%</span>
                </div>
                <div style="background:rgba(255,255,255,0.1); height:8px; border-radius:4px; overflow:hidden;">
                    <div style="width:{spam_prob*100:.1f}%; background:#E10600; height:100%; border-radius:4px; box-shadow:0 0 10px #E10600;"></div>
                </div>
            </div>
            <div>
                <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem;">
                    <span>Safe Probability</span><span style="color:#60A5FA;">{ham_prob*100:.1f}%</span>
                </div>
                <div style="background:rgba(255,255,255,0.1); height:8px; border-radius:4px; overflow:hidden;">
                    <div style="width:{ham_prob*100:.1f}%; background:#3B82F6; height:100%; border-radius:4px; box-shadow:0 0 10px #3B82F6;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Word Signals
        vec = vectorizer.transform([sms])
        spam_i, ham_i = classes.index("SPAM"), classes.index("NOT SPAM")
        log_diff = classifier.feature_log_prob_[spam_i] - classifier.feature_log_prob_[ham_i]
        scores = [(feature_names[i], float(vec[0, i]) * float(log_diff[i])) for i in vec.nonzero()[1]]
        scores.sort(key=lambda x: abs(x[1]), reverse=True)
        top = scores[:6]
        
        if top:
            chips = "".join(f'<span class="chip spam">{w}</span>' for w, s in top if s > 0)
            chips += "".join(f'<span class="chip ham">{w}</span>' for w, s in top if s < 0)
            st.markdown(f'<div class="content-card"><h3>NLP Extracted Signals</h3><div>{chips}</div></div>', unsafe_allow_html=True)

# ---------------- TAB 2: LIVE EMAIL ----------------
with tab_email:
    st.markdown('<div class="content-card"><h3>Live IMAP Integration</h3>', unsafe_allow_html=True)
    st.markdown("<p>Connect your Gmail or Outlook inbox to classify live emails using the Naive Bayes model.</p>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.85rem; color:#FF4D4D; background:rgba(225,6,0,0.1); padding:0.8rem; border-radius:8px;'><b>Note:</b> Use an App Password, not your standard password.</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        email_provider = st.selectbox("Provider", ["Gmail", "Outlook"])
        email_user = st.text_input("Email Address")
    with col2:
        email_pass = st.text_input("App Password", type="password")
        num_emails = st.number_input("Emails to fetch", min_value=1, max_value=10, value=5)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🔄 Fetch & Analyze", type="primary", use_container_width=True):
        if not email_user or not email_pass:
            st.warning("Please enter credentials.")
        else:
            with st.spinner("Connecting to mail server..."):
                try:
                    if email_provider == "Gmail": mail = imaplib.IMAP4_SSL("imap.gmail.com")
                    else: mail = imaplib.IMAP4_SSL("outlook.office365.com")
                    
                    mail.login(email_user, email_pass)
                    mail.select("inbox")
                    status, messages = mail.search(None, "ALL")
                    mail_ids = messages[0].split()
                    latest_email_ids = mail_ids[-num_emails:]

                    if not latest_email_ids:
                        st.info("No emails found.")
                    else:
                        st.success(f"Successfully analyzed {len(latest_email_ids)} emails.")
                        for e_id in reversed(latest_email_ids):
                            res, msg = mail.fetch(e_id, "(RFC822)")
                            for response_part in msg:
                                if isinstance(response_part, tuple):
                                    msg_obj = email.message_from_bytes(response_part[1])
                                    subject, encoding = decode_header(msg_obj["Subject"])[0]
                                    if isinstance(subject, bytes): subject = subject.decode(encoding if encoding else "utf-8")
                                    
                                    body = ""
                                    if msg_obj.is_multipart():
                                        for part in msg_obj.walk():
                                            if part.get_content_type() == "text/plain":
                                                body = part.get_payload(decode=True).decode()
                                                break
                                    else:
                                        body = msg_obj.get_payload(decode=True).decode()
                                    
                                    snippet = (body if body else subject)[:300].replace("\n", " ").strip()
                                    prediction = model.predict([snippet])[0]
                                    
                                    if prediction == "SPAM":
                                        st.markdown(f'<div class="result-card spam" style="padding:1rem;"><div style="font-size:1.5rem;">🚨</div><div><p style="margin:0; font-weight:700; color:#FF4D4D;">SPAM: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                                    else:
                                        st.markdown(f'<div class="result-card ham" style="padding:1rem;"><div style="font-size:1.5rem;">🛡️</div><div><p style="margin:0; font-weight:700; color:#60A5FA;">SAFE: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                    mail.logout()
                except Exception as e:
                    st.error(f"Error: {e}")

# ---------------- TAB 3: DATABASE ----------------
with tab_insights:
    col_hist, col_metrics = st.columns([1.5, 1])
    
    with col_hist:
        st.markdown('<div class="content-card"><h3>Recent Scans (Session)</h3>', unsafe_allow_html=True)
        if not st.session_state.history:
            st.info("No messages scanned yet.")
        else:
            for h in st.session_state.history:
                color = "#FF4D4D" if h["label"] == "SPAM" else "#60A5FA"
                st.markdown(f'<div style="display:flex; justify-content:space-between; padding:1rem; background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:10px; margin-bottom:0.5rem;"><span style="color:#CBD5E1; font-size:0.9rem;">{h["text"][:50]}...</span><span style="color:{color}; font-weight:700; font-size:0.8rem;">{h["label"]}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_metrics:
        st.markdown('<div class="content-card"><h3>Cloud Database Metrics</h3>', unsafe_allow_html=True)
        with engine.connect() as conn:
            s_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='SPAM'")).scalar()
            h_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='NOT SPAM'")).scalar()
        
        st.markdown(f"""
            <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>Total Records</span> <b style="color:#FFF;">{total_db_messages:,}</b></p>
            <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>Spam Records</span> <b style="color:#FF4D4D;">{s_count:,}</b></p>
            <p style="display:flex; justify-content:space-between;"><span>Safe Records</span> <b style="color:#60A5FA;">{h_count:,}</b></p>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧠 Continuous Learning Engine")
    st.markdown('<div class="content-card">', unsafe_allow_html=True)
    new_msg = st.text_area("Inject New Training Data:", placeholder="Type a new message pattern here...")
    new_label = st.selectbox("Classification:", ["SPAM", "NOT SPAM"])
    
    if st.button("💾 Save & Retrain AI", type="primary"):
        if new_msg.strip():
            with engine.connect() as conn:
                conn.execute(
                    text("INSERT INTO messages (label, message) VALUES (:l, :m)"),
                    {"l": new_label, "m": new_msg.strip()}
                )
                conn.commit()
            st.cache_resource.clear()
            st.success(f"Stored as {new_label}. AI Retrained successfully!")
            time.sleep(1)
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- TAB 4: ABOUT ----------------
with tab_about:
    st.markdown("""
    <div class="content-card">
        <h3>1. Cloud Data Ingestion</h3>
        <p>On initialization, the app queries a <b>Supabase PostgreSQL</b> database. If empty, it automatically fetches the UCI SMS Spam Collection dataset (5,572 messages) and populates the cloud database.</p>
    </div>
    <div class="content-card">
        <h3>2. NLP Preprocessing</h3>
        <p>Scikit-Learn's <b>TfidfVectorizer</b> tokenizes the text and converts it into numerical arrays, emphasizing unique words (like "prize") while ignoring common noise.</p>
    </div>
    <div class="content-card">
        <h3>3. Naive Bayes Classification</h3>
        <p>A <b>Multinomial Naive Bayes</b> classifier calculates the probability of a message being spam. It is highly efficient for high-dimensional text data.</p>
    </div>
    <div class="content-card">
        <h3>4. Zero-Downtime Retraining</h3>
        <p>When new data is injected via the Insights tab, the app executes an SQL <code>INSERT</code>, clears the Streamlit resource cache, and instantly refits the model in real-time.</p>
    </div>
    """, unsafe_allow_html=True)