import streamlit as st
import streamlit.components.v1 as components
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
from sqlalchemy import text, create_engine
from sqlalchemy.pool import NullPool

# ============================================================
# 1. PAGE CONFIG & DATABASE
# ============================================================
st.set_page_config(
    page_title="Aegis SMS | Premium Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Connect to Supabase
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
            try:
                url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
                response = urllib.request.urlopen(url)
                with zipfile.ZipFile(io.BytesIO(response.read())) as z:
                    with z.open("SMSSpamCollection") as f:
                        df = pd.read_csv(f, sep='\t', names=['label', 'message'])
                        df['label'] = df['label'].map({'ham': 'NOT SPAM', 'spam': 'SPAM'})
                        df.to_sql('messages', engine, if_exists='append', index=False)
            except Exception as e:
                pass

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
# 2. MASSIVE CSS INJECTION (PREMIUM LUXURY UI)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0a0a1a;
    --surface: rgba(20, 20, 35, 0.7);
    --border: rgba(124, 58, 237, 0.2);
    --violet: #7C3AED;
    --cyan: #06B6D4;
    --rose: #F43F5E;
    --emerald: #10B981;
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--violet); border-radius: 4px; }

/* Global Base */
html, body, [class*="st-"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: -0.02em;
}
.stApp {
    background-color: var(--bg);
    background-image: 
        radial-gradient(circle at 15% 50%, rgba(124, 58, 237, 0.15), transparent 40%),
        radial-gradient(circle at 85% 30%, rgba(6, 182, 212, 0.1), transparent 40%);
    color: #E2E8F0;
}
#MainMenu, footer, header { visibility: hidden; }

/* 3D Tilt Cards (Magnetic Hover) */
.hover-tilt {
    transition: transform 0.2s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.2s ease;
    transform-style: preserve-3d;
}
.hover-tilt:hover {
    transform: perspective(800px) rotateX(2deg) rotateY(2deg) translateY(-5px);
    box-shadow: 0 20px 40px rgba(0,0,0,0.5), 0 0 40px rgba(124, 58, 237, 0.15);
}

/* Frosted Sidebar */
[data-testid="stSidebar"] {
    background: rgba(10, 10, 26, 0.6) !important;
    backdrop-filter: blur(20px);
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

/* Shimmering Primary Button */
div.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #7C3AED 0%, #06B6D4 50%, #7C3AED 100%) !important;
    background-size: 200% auto !important;
    color: #fff !important;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 0.8rem 2rem;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4);
    animation: shimmer 3s infinite linear;
}
div.stButton > button[kind="primary"]:hover {
    background-position: right center !important;
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.6);
    transform: translateY(-2px);
}
@keyframes shimmer { to { background-position: 200% center; } }

/* Input Focus Gradient Border */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    background: rgba(0, 0, 0, 0.3) !important;
    color: #fff !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 20px rgba(6, 182, 212, 0.2) !important;
}

/* Modern Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 2rem; background: transparent; border-bottom: 1px solid rgba(255,255,255,0.05);
}
.stTabs [data-baseweb="tab"] {
    background: transparent; color: #64748B; font-weight: 600; padding: 1rem 0;
    border: none; border-bottom: 2px solid transparent; transition: all 0.3s ease;
}
.stTabs [aria-selected="true"] { 
    color: #fff !important; 
    border-bottom: 2px solid var(--violet) !important; 
    text-shadow: 0 0 10px rgba(124, 58, 237, 0.5);
}

/* Blur-to-Sharp Result Animation */
@keyframes slideUpBlur {
    0% { opacity: 0; transform: translateY(30px); filter: blur(10px); }
    100% { opacity: 1; transform: translateY(0); filter: blur(0); }
}
.result-card {
    padding: 2rem; border-radius: 16px; margin-top: 1.5rem; display: flex; align-items: center; gap: 1.5rem;
    animation: slideUpBlur 0.6s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
    backdrop-filter: blur(10px);
}
.result-card.spam { 
    background: rgba(225, 6, 0, 0.1); 
    border: 1px solid rgba(225, 6, 0, 0.3); 
    box-shadow: 0 0 40px rgba(225, 6, 0, 0.15), inset 0 0 20px rgba(225, 6, 0, 0.1);
}
.result-card.ham { 
    background: rgba(16, 185, 129, 0.1); 
    border: 1px solid rgba(16, 185, 129, 0.3); 
    box-shadow: 0 0 40px rgba(16, 185, 129, 0.15), inset 0 0 20px rgba(16, 185, 129, 0.1);
}

/* Bouncy Word Chips */
@keyframes popIn { 
    0% { transform: scale(0); opacity: 0; } 
    70% { transform: scale(1.15); opacity: 1; } 
    100% { transform: scale(1); opacity: 1; } 
}
.chip { 
    display: inline-block; padding: 0.4rem 1rem; border-radius: 8px; margin: 0.3rem; 
    font-weight: 600; font-size: 0.85rem; animation: popIn 0.4s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
}
.chip.spam { background: rgba(244, 63, 94, 0.15); color: #FF4D4D; border: 1px solid rgba(244, 63, 94, 0.3); box-shadow: inset 0 0 10px rgba(244, 63, 94, 0.2); }
.chip.ham { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); box-shadow: inset 0 0 10px rgba(16, 185, 129, 0.2); }

/* Layout */
.block-container { padding-top: 1rem; max-width: 1200px; }
.content-card {
    background: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. 3D HERO SECTION & PARTICLE CANVAS (HTML/JS INJECTION)
# ============================================================
# We use an iframe component to render the true 3D shield and particle constellation
hero_html = """
<!DOCTYPE html>
<html>
<head>
<style>
    body { margin: 0; overflow: hidden; background: transparent; font-family: 'Plus Jakarta Sans', sans-serif; }
    #canvas-container { position: absolute; top: 0; left: 0; width: 100%; height: 100%; z-index: 1; }
    .hero-content { position: relative; z-index: 2; display: flex; align-items: center; justify-content: space-between; padding: 4rem 3rem; height: 100%; box-sizing: border-box;}
    
    .text-content { max-width: 60%; }
    h1 { color: #fff; font-size: 4rem; font-weight: 800; line-height: 1.1; margin: 0 0 1rem 0; letter-spacing: -0.03em;}
    h1 span { color: #7C3AED; text-shadow: 0 0 20px rgba(124,58,237,0.6); }
    p { color: #94A3B8; font-size: 1.2rem; line-height: 1.6; }

    /* 3D Shield */
    .shield-container { perspective: 1000px; width: 200px; height: 240px; }
    .shield {
        width: 100%; height: 100%; position: relative;
        transform-style: preserve-3d;
        animation: floatRotate 6s ease-in-out infinite, pulseGlow 2s infinite alternate;
    }
    
    @keyframes floatRotate {
        0%, 100% { transform: rotateY(15deg) rotateX(10deg) translateY(0); }
        50% { transform: rotateY(-15deg) rotateX(-10deg) translateY(-20px); }
    }
    @keyframes pulseGlow {
        0% { filter: drop-shadow(0 0 15px rgba(124,58,237,0.5)); }
        100% { filter: drop-shadow(0 0 40px rgba(6,182,212,0.8)); }
    }
    
    .shield svg { width: 100%; height: 100%; }
    .shield-front { fill: rgba(124, 58, 237, 0.2); stroke: #7C3AED; stroke-width: 2; }
    .shield-edge { fill: rgba(6, 182, 212, 0.4); stroke: #06B6D4; stroke-width: 2; }
</style>
</head>
<body>
    <div id="canvas-container"></div>
    <div class="hero-content">
        <div class="text-content">
            <h1>Aegis <span>SMS Defense</span></h1>
            <p>An enterprise-grade Natural Language Processing pipeline designed to detect, analyze, and neutralize malicious SMS payloads in real-time.</p>
        </div>
        <div class="shield-container">
            <div class="shield">
                <svg viewBox="0 0 100 120">
                    <!-- True 3D CSS representation via SVG layers -->
                    <path class="shield-edge" d="M 50 0 L 100 20 L 100 70 Q 100 100 50 120 Q 0 100 0 70 L 0 20 Z" transform="translate(5, 5)"/>
                    <path class="shield-front" d="M 50 0 L 100 20 L 100 70 Q 100 100 50 120 Q 0 100 0 70 L 0 20 Z"/>
                    <path d="M 50 30 L 80 45 L 80 70 Q 80 90 50 100 Q 20 90 20 70 L 20 45 Z" fill="#0a0a1a" stroke="#7C3AED" stroke-width="1.5"/>
                    <text x="50" y="75" font-size="30" text-anchor="middle" fill="#7C3AED" font-weight="bold">🛡️</text>
                </svg>
            </div>
        </div>
    </div>

<script>
    // Particle Constellation Effect
    const canvas = document.createElement('canvas');
    const container = document.getElementById('canvas-container');
    canvas.width = container.clientWidth;
    canvas.height = container.clientHeight;
    container.appendChild(canvas);
    const ctx = canvas.getContext('2d');

    let particles = [];
    const particleCount = 80;
    const colors = ['#7C3AED', '#06B6D4'];

    for (let i = 0; i < particleCount; i++) {
        particles.push({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            vx: (Math.random() - 0.5) * 0.5,
            vy: (Math.random() - 0.5) * 0.5,
            radius: Math.random() * 2 + 1,
            color: colors[Math.floor(Math.random() * colors.length)]
        });
    }

    function animate() {
        requestAnimationFrame(animate);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        particles.forEach(p => {
            p.x += p.vx;
            p.y += p.vy;
            if (p.x < 0 || p.x > canvas.width) p.vx *= -1;
            if (p.y < 0 || p.y > canvas.height) p.vy *= -1;
            
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.radius, 0, Math.PI * 2);
            ctx.fillStyle = p.color;
            ctx.fill();
        });

        // Connect lines
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 120) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.strokeStyle = `rgba(124, 58, 237, ${1 - dist / 120})`;
                    ctx.lineWidth = 1;
                    ctx.stroke();
                }
            }
        }
    }
    animate();
</script>
</body>
</html>
"""

components.html(hero_html, height=350, scrolling=False)

# ============================================================
# 4. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("<h3 style='color:#fff;'>🛡️ System Core</h3>", unsafe_allow_html=True)
    st.markdown('<p style="color:#06B6D4;font-size:0.8rem;font-weight:700;letter-spacing:0.1em;display:flex;align-items:center;gap:8px;"><span style="display:inline-block;width:8px;height:8px;background:#06B6D4;border-radius:50%;box-shadow:0 0 10px #06B6D4;animation:pulse 2s infinite;"></span> CLOUD CONNECTED</p>', unsafe_allow_html=True)
    
    total = len(st.session_state.history)
    spam_ct = sum(1 for h in st.session_state.history if h["label"] == "SPAM")
    
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="content-card" style="padding:1rem;text-align:center;"><p style="font-size:1.8rem;font-weight:800;color:#fff;margin:0;">{total}</p><p style="font-size:0.7rem;letter-spacing:0.1em;color:#64748B;margin:0;">SCANNED</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="content-card" style="padding:1rem;text-align:center;"><p style="font-size:1.8rem;font-weight:800;color:#F43F5E;margin:0;">{spam_ct}</p><p style="font-size:0.7rem;letter-spacing:0.1em;color:#64748B;margin:0;">THREATS</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("<p style='color:#fff;font-weight:600;'>Database Architecture</p>", unsafe_allow_html=True)
    st.caption(f"Engine: Supabase PostgreSQL")
    st.caption(f"Corpus: {total_db_messages:,} records")
    
    st.write("")
    if st.button("🗑️ Clear Session Logs", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ============================================================
# 5. MAIN APP LOGIC
# ============================================================
tab_detect, tab_email, tab_insights, tab_about = st.tabs(["⚡ Threat Scanner", "📧 Live Email", "📊 Database", "📖 Documentation"])

with tab_detect:
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🎲 Pull Random Threat", use_container_width=True): st.session_state.sms_input = get_random_message("SPAM")
    with col_btn2:
        if st.button("💬 Pull Safe Message", use_container_width=True): st.session_state.sms_input = get_random_message("NOT SPAM")
            
    sms = st.text_area("MESSAGE TO ANALYZE", key="sms_input", height=120, placeholder="Paste or type a message here...")
    check = st.button("🚀 Initiate Scan", type="primary", use_container_width=True)
    
    if check and sms.strip():
        # Skeleton Shimmer Effect
        skeleton = st.empty()
        skeleton.markdown("""
            <div style="height:100px; background:linear-gradient(90deg, rgba(255,255,255,0.05) 25%, rgba(255,255,255,0.1) 50%, rgba(255,255,255,0.05) 75%); background-size:200% 100%; animation: shimmer 1.5s infinite; border-radius:16px; margin-top:1.5rem;"></div>
            <style>@keyframes shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}</style>
        """, unsafe_allow_html=True)
        
        time.sleep(0.6) # Simulate processing
        
        prediction = model.predict([sms])[0]
        proba = model.predict_proba([sms])[0]
        spam_prob = float(proba[classes.index("SPAM")])
        ham_prob = float(proba[classes.index("NOT SPAM")])
        st.session_state.history.insert(0, {"text": sms.strip(), "label": prediction})
        
        skeleton.empty()

        if prediction == "SPAM":
            st.markdown(f'<div class="result-card spam"><div style="font-size:3rem;">🚨</div><div><p style="font-size:1.8rem;font-weight:800;color:#FF4D4D;margin:0;">Threat Detected</p><p style="margin:0;color:#CBD5E1;">This message exhibits high-risk spam characteristics.</p></div></div>', unsafe_allow_html=True)
            # Vignette effect
            st.markdown('<div style="position:fixed;top:0;left:0;width:100vw;height:100vh;box-shadow:inset 0 0 150px rgba(244,63,94,0.4);pointer-events:none;animation:fadeInOut 1.5s ease-out forwards;z-index:9999;"></div><style>@keyframes fadeInOut{0%{opacity:1}100%{opacity:0}}</style>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card ham"><div style="font-size:3rem;">🛡️</div><div><p style="font-size:1.8rem;font-weight:800;color:#34D399;margin:0;">Secure (Not Spam)</p><p style="margin:0;color:#CBD5E1;">No malicious patterns detected in this message.</p></div></div>', unsafe_allow_html=True)
            # Confetti effect
            st.markdown('<div style="position:fixed;top:0;left:0;width:100vw;height:100vh;pointer-events:none;z-index:9999;" id="confetti-container"></div><script>for(let i=0;i<50;i++){let el=document.createElement("div");el.style.position="absolute";el.style.left="50%";el.style.top="80%";el.style.width="10px";el.style.height="10px";el.style.background=`hsl(${Math.random()*360},100%,50%)`;el.style.animation=`pop ${1+Math.random()}s ease-out forwards`;el.style.transform=`rotate(${Math.random()*360}deg)`;el.style.borderRadius="50%";document.getElementById("confetti-container").appendChild(el);}</script><style>@keyframes pop{0%{transform:translateY(0) scale(1);opacity:1}100%{transform:translateY(-200px) translateX(${Math.random()*200-100}px) scale(0);opacity:0}}</style>', unsafe_allow_html=True)

        # Spring Confidence Bars
        st.markdown(f"""
        <div class="content-card" style="margin-top:1.5rem;">
            <h3 style="color:#fff;">AI Confidence Matrix</h3>
            <div style="margin-bottom:1rem;">
                <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem;">
                    <span>Spam Probability</span><span style="color:#FF4D4D;">{spam_prob*100:.1f}%</span>
                </div>
                <div style="background:rgba(255,255,255,0.1); height:10px; border-radius:5px; overflow:hidden;">
                    <div style="width:{spam_prob*100:.1f}%; background:linear-gradient(90deg, #F43F5E, #E11D48); height:100%; border-radius:5px; animation:springFill 1s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;"></div>
                </div>
            </div>
            <div>
                <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem;">
                    <span>Safe Probability</span><span style="color:#34D399;">{ham_prob*100:.1f}%</span>
                </div>
                <div style="background:rgba(255,255,255,0.1); height:10px; border-radius:5px; overflow:hidden;">
                    <div style="width:{ham_prob*100:.1f}%; background:linear-gradient(90deg, #10B981, #059669); height:100%; border-radius:5px; animation:springFill 1s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;"></div>
                </div>
            </div>
        </div>
        <style>@keyframes springFill { 0% { transform: scaleX(0); transform-origin: left; } 100% { transform: scaleX(1); transform-origin: left; } }</style>
        """, unsafe_allow_html=True)

        # Word Chips (Staggered pop-in)
        vec = vectorizer.transform([sms])
        spam_i, ham_i = classes.index("SPAM"), classes.index("NOT SPAM")
        log_diff = classifier.feature_log_prob_[spam_i] - classifier.feature_log_prob_[ham_i]
        scores = [(feature_names[i], float(vec[0, i]) * float(log_diff[i])) for i in vec.nonzero()[1]]
        scores.sort(key=lambda x: abs(x[1]), reverse=True)
        top = scores[:8]
        
        if top:
            chips_html = ""
            delay = 0.1
            for w, s in top:
                chip_class = "spam" if s > 0 else "ham"
                chips_html += f'<span class="chip {chip_class}" style="animation-delay: {delay}s;">{w}</span>'
                delay += 0.1
            
            st.markdown(f'<div class="content-card"><h3 style="color:#fff;">NLP Extracted Signals</h3><div>{chips_html}</div></div>', unsafe_allow_html=True)

# ---------------- TAB 2: LIVE EMAIL ----------------
with tab_email:
    st.markdown('<div class="content-card"><h3 style="color:#fff;">Live IMAP Integration</h3>', unsafe_allow_html=True)
    st.markdown("<p>Connect your Gmail or Outlook inbox to classify live emails.</p>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        email_provider = st.selectbox("Provider", ["Gmail", "Outlook"])
        email_user = st.text_input("Email Address")
    with col2:
        email_pass = st.text_input("App Password", type="password")
        num_emails = st.number_input("Emails to fetch", 1, 10, 5)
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
                                        st.markdown(f'<div class="result-card ham" style="padding:1rem;"><div style="font-size:1.5rem;">🛡️</div><div><p style="margin:0; font-weight:700; color:#34D399;">SAFE: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                    mail.logout()
                except Exception as e:
                    st.error(f"Error: {e}")

# ---------------- TAB 3: DATABASE ----------------
with tab_insights:
    col_hist, col_metrics = st.columns([1.5, 1])
    
    with col_hist:
        st.markdown('<div class="content-card"><h3 style="color:#fff;">Recent Scans (Session)</h3>', unsafe_allow_html=True)
        if not st.session_state.history:
            st.info("No messages scanned yet.")
        else:
            for h in st.session_state.history:
                color = "#FF4D4D" if h["label"] == "SPAM" else "#34D399"
                st.markdown(f'<div style="display:flex; justify-content:space-between; padding:1rem; background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05); border-radius:10px; margin-bottom:0.5rem; animation:slideInRight 0.4s ease-out forwards;"><span style="color:#CBD5E1; font-size:0.9rem;">{h["text"][:50]}...</span><span style="color:{color}; font-weight:700; font-size:0.8rem;">{h["label"]}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<style>@keyframes slideInRight { from { opacity: 0; transform: translateX(30px); } to { opacity: 1; transform: translateX(0); } }</style>', unsafe_allow_html=True)

    with col_metrics:
        st.markdown('<div class="content-card"><h3 style="color:#fff;">Cloud Database Metrics</h3>', unsafe_allow_html=True)
        with engine.connect() as conn:
            s_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='SPAM'")).scalar()
            h_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='NOT SPAM'")).scalar()
        
        st.markdown(f"""
            <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>Total Records</span> <b style="color:#FFF;">{total_db_messages:,}</b></p>
            <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>Spam Records</span> <b style="color:#F43F5E;">{s_count:,}</b></p>
            <p style="display:flex; justify-content:space-between;"><span>Safe Records</span> <b style="color:#10B981;">{h_count:,}</b></p>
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
    <div class="content-card hover-tilt">
        <h3 style="color:#fff;">1. Cloud Data Ingestion</h3>
        <p>On initialization, the app queries a <b>Supabase PostgreSQL</b> database. If empty, it automatically fetches the UCI SMS Spam Collection dataset (5,572 messages) and populates the cloud database.</p>
    </div>
    <div class="content-card hover-tilt">
        <h3 style="color:#fff;">2. NLP Preprocessing</h3>
        <p>Scikit-Learn's <b>TfidfVectorizer</b> tokenizes the text and converts it into numerical arrays, emphasizing unique words (like "prize") while ignoring common noise.</p>
    </div>
    <div class="content-card hover-tilt">
        <h3 style="color:#fff;">3. Naive Bayes Classification</h3>
        <p>A <b>Multinomial Naive Bayes</b> classifier calculates the probability of a message being spam. It is highly efficient for high-dimensional text data.</p>
    </div>
    <div class="content-card hover-tilt">
        <h3 style="color:#fff;">4. Zero-Downtime Retraining</h3>
        <p>When new data is injected via the Insights tab, the app executes an SQL <code>INSERT</code>, clears the Streamlit resource cache, and instantly refits the model in real-time.</p>
    </div>
    """, unsafe_allow_html=True)