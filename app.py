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
# 1. PAGE CONFIG & DATABASE SETUP
# ============================================================
st.set_page_config(
    page_title="Aegis | Intelligent Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Connect to Supabase (PostgreSQL)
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
            except Exception:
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
# 2. GLOBAL CSS (Premium Dark Theme)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');

/* Hide only the top header and footer */
#MainMenu, footer, header { visibility: hidden; }

.stApp {
    background-color: #05050A;
    background-image: radial-gradient(circle at 50% 0%, #1a103c 0%, #05050A 60%);
    font-family: 'Inter', sans-serif;
    color: #E2E8F0;
}
.block-container { padding-top: 2rem !important; max-width: 1100px !important; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0A0A14 !important;
    border-right: 1px solid rgba(255,255,255,0.05);
}
.stat-card {
    background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px; padding: 1rem; text-align: center; margin-bottom: 0.5rem;
}
.stat-value { font-size: 1.8rem; font-weight: 800; color: #FFFFFF; margin: 0; }
.stat-value.spam { color: #F43F5E; }
.stat-label { font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase; color: #64748B; margin: 0; }

/* Inputs */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    background: rgba(255, 255, 255, 0.03) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1rem !important;
    padding: 1rem !important;
    transition: all 0.3s ease !important;
}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: #00DFFF !important;
    box-shadow: 0 0 20px rgba(0, 223, 255, 0.2) !important;
}

/* Buttons */
div.stButton > button {
    background: rgba(255, 255, 255, 0.05) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.7rem 1.5rem !important;
    transition: all 0.3s ease !important;
}
div.stButton > button:hover {
    background: rgba(255, 255, 255, 0.1) !important;
    border-color: rgba(255, 255, 255, 0.3) !important;
    transform: translateY(-2px);
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #00DFFF 0%, #7C3AED 100%) !important;
    border: none !important;
    box-shadow: 0 10px 25px rgba(0, 223, 255, 0.3) !important;
    font-weight: 700 !important;
}
div.stButton > button[kind="primary"]:hover {
    box-shadow: 0 15px 35px rgba(0, 223, 255, 0.5) !important;
    transform: translateY(-3px);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1rem; background: transparent; border-bottom: 1px solid rgba(255,255,255,0.05); }
.stTabs [data-baseweb="tab"] { color: #64748B; font-size: 1rem; font-weight: 600; padding: 1rem; border: none; transition: all 0.3s; }
.stTabs [aria-selected="true"] { color: #00DFFF !important; border-bottom: 2px solid #00DFFF !important; }

/* Glass Panel */
.glass-panel {
    background: rgba(15, 15, 25, 0.5);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 20px;
    padding: 2rem;
    margin-top: 1rem;
    box-shadow: 0 20px 40px rgba(0,0,0,0.4);
}

/* Result Cards */
.result-card {
    padding: 1.5rem; border-radius: 16px; margin-top: 1rem; display: flex; align-items: center; gap: 1.5rem;
    backdrop-filter: blur(10px); border: 1px solid rgba(255, 255, 255, 0.1); animation: slideUp 0.5s ease;
}
.result-card.spam { background: linear-gradient(135deg, rgba(244, 63, 94, 0.15) 0%, rgba(225, 6, 0, 0.05) 100%); border-color: rgba(244, 63, 94, 0.3); }
.result-card.ham { background: linear-gradient(135deg, rgba(0, 223, 255, 0.15) 0%, rgba(59, 130, 246, 0.05) 100%); border-color: rgba(0, 223, 255, 0.3); }
@keyframes slideUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

/* Bars */
.bar-track { background: rgba(255,255,255,0.05); height: 8px; border-radius: 4px; overflow: hidden; margin-bottom: 1rem; }
.bar-fill.spam { background: #F43F5E; box-shadow: 0 0 10px #F43F5E; }
.bar-fill.ham { background: #00DFFF; box-shadow: 0 0 10px #00DFFF; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("<h3 style='color:#fff;'>🛡️ System Core</h3>", unsafe_allow_html=True)
    st.markdown('<p style="color:#00DFFF;font-size:0.8rem;font-weight:700;letter-spacing:0.1em;">● CLOUD CONNECTED</p>', unsafe_allow_html=True)
    
    total = len(st.session_state.history)
    spam_ct = sum(1 for h in st.session_state.history if h["label"] == "SPAM")
    
    c1, c2 = st.columns(2)
    with c1: st.markdown(f'<div class="stat-card"><p class="stat-value">{total}</p><p class="stat-label">Scanned</p></div>', unsafe_allow_html=True)
    with c2: st.markdown(f'<div class="stat-card"><p class="stat-value spam">{spam_ct}</p><p class="stat-label">Threats</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown("**Database Architecture**")
    st.caption(f"Engine: Supabase PostgreSQL")
    st.caption(f"Corpus: {total_db_messages:,} records")
    st.write("")
    if st.button("🗑️ Clear Session Logs", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ============================================================
# 4. THE NEW 3D HERO SECTION
# ============================================================
hero_html = r"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
* { margin: 0; padding: 0; box-sizing: border-box; }
body { background: transparent; font-family: 'Inter', sans-serif; overflow: hidden; }
.hero {
    position: relative; width: 100%; height: 460px; overflow: hidden; border-radius: 24px;
    background: radial-gradient(ellipse at 75% 48%, rgba(93, 48, 190, 0.20), transparent 38%),
                radial-gradient(ellipse at 15% 90%, rgba(0, 190, 255, 0.10), transparent 40%),
                linear-gradient(120deg, #080914 0%, #0b0d1c 55%, #100b24 100%);
    border: 1px solid rgba(150, 130, 255, 0.17);
}
#scene { position: absolute; inset: 0; width: 100%; height: 100%; z-index: 1; }
.hero-content { position: absolute; z-index: 3; top: 50%; left: 7%; transform: translateY(-50%); width: 52%; pointer-events: none; }
.eyebrow {
    display: inline-flex; align-items: center; gap: 9px; padding: 8px 13px; border-radius: 30px;
    border: 1px solid rgba(0, 225, 255, 0.25); background: rgba(0, 200, 255, 0.07);
    color: #65eaff; font-size: 10px; font-weight: 700; letter-spacing: 2px; margin-bottom: 23px;
}
.status-dot { width: 7px; height: 7px; background: #35f3bd; border-radius: 50%; box-shadow: 0 0 12px #35f3bd; animation: pulse 1.6s infinite; }
h1 { color: #ffffff; font-size: clamp(35px, 5vw, 59px); font-weight: 900; letter-spacing: -3px; line-height: 1.08; margin-bottom: 18px; }
.gradient-text { background: linear-gradient(95deg, #a88aff, #52dfff, #a88aff); background-size: 200% auto; color: transparent; background-clip: text; -webkit-background-clip: text; animation: gradient 5s linear infinite; }
.description { color: #a3a8c1; font-size: 14px; line-height: 1.8; max-width: 420px; margin-bottom: 27px; }
.hero-tags { display: flex; flex-wrap: wrap; gap: 9px; }
.tag { color: #c4c8dd; font-size: 10px; padding: 9px 13px; border: 1px solid rgba(165, 165, 255, 0.16); border-radius: 8px; background: rgba(255,255,255,0.035); }
.tag span { color: #70e8ff; margin-right: 5px; }
.hero-label { position: absolute; z-index: 3; right: 8%; bottom: 35px; color: rgba(166, 174, 220, 0.65); font-size: 9px; letter-spacing: 3px; pointer-events: none; }
.corner { position: absolute; width: 24px; height: 24px; border-color: rgba(99, 220, 255, 0.65); border-style: solid; z-index: 4; }
.top-left { top: 17px; left: 17px; border-width: 1px 0 0 1px; }
.top-right { top: 17px; right: 17px; border-width: 1px 1px 0 0; }
.bottom-left { bottom: 17px; left: 17px; border-width: 0 0 1px 1px; }
.bottom-right { bottom: 17px; right: 17px; border-width: 0 1px 1px 0; }
@keyframes pulse { 50% { opacity: 0.35; transform: scale(0.7); } }
@keyframes gradient { to { background-position: 200% center; } }
@media(max-width: 650px) { .hero { height: 440px; } .hero-content { width: 85%; left: 7%; top: 42%; } h1 { font-size: 39px; } .description { font-size: 12px; } .hero-label { display: none; } }
</style>
</head>
<body>
<div class="hero">
    <div class="corner top-left"></div>
    <div class="corner top-right"></div>
    <div class="corner bottom-left"></div>
    <div class="corner bottom-right"></div>
    <canvas id="scene"></canvas>
    <div class="hero-content">
        <div class="eyebrow"><span class="status-dot"></span>AI-POWERED SECURITY SYSTEM</div>
        <h1>Your Messages.<br><span class="gradient-text">Our Intelligence.</span></h1>
        <p class="description">Detect malicious messages before they reach you. Aegis SMS combines Natural Language Processing and machine learning to identify spam threats with intelligent message analysis.</p>
        <div class="hero-tags">
            <div class="tag"><span>✦</span> AI Detection</div>
            <div class="tag"><span>◈</span> NLP Analysis</div>
            <div class="tag"><span>⬡</span> Threat Protection</div>
        </div>
    </div>
    <div class="hero-label">AEGIS DEFENSE SYSTEM / ACTIVE</div>
</div>

<script type="module">
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
const canvas = document.getElementById("scene");
const container = canvas.parentElement;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, container.clientWidth / container.clientHeight, 0.1, 100);
camera.position.set(0, 0, 9);
const renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setClearColor(0x000000, 0);
scene.add(new THREE.AmbientLight(0xffffff, 1.1));
const cyanLight = new THREE.PointLight(0x00dfff, 35, 15); cyanLight.position.set(3, 3, 5); scene.add(cyanLight);
const violetLight = new THREE.PointLight(0x864cff, 35, 15); violetLight.position.set(-3, -2, 4); scene.add(violetLight);
const shieldGroup = new THREE.Group(); shieldGroup.position.set(2.65, 0.05, 0); scene.add(shieldGroup);
const shieldShape = new THREE.Shape();
shieldShape.moveTo(0, 1.9);
shieldShape.bezierCurveTo(0.65, 1.65, 1.05, 1.65, 1.2, 1.55);
shieldShape.lineTo(1.1, 0.15);
shieldShape.bezierCurveTo(1.0, -0.65, 0.45, -1.35, 0, -1.75);
shieldShape.bezierCurveTo(-0.45, -1.35, -1.0, -0.65, -1.1, 0.15);
shieldShape.lineTo(-1.2, 1.55);
shieldShape.bezierCurveTo(-1.05, 1.65, -0.65, 1.65, 0, 1.9);
const shieldGeometry = new THREE.ExtrudeGeometry(shieldShape, { depth: 0.22, bevelEnabled: true, bevelSegments: 5, steps: 1, bevelSize: 0.08, bevelThickness: 0.08 });
shieldGeometry.center();
const shieldMaterial = new THREE.MeshPhysicalMaterial({ color: 0x171b42, metalness: 0.65, roughness: 0.22, transparent: true, opacity: 0.94, emissive: 0x272080, emissiveIntensity: 0.45, clearcoat: 1, clearcoatRoughness: 0.15 });
const shield = new THREE.Mesh(shieldGeometry, shieldMaterial); shield.scale.set(1.0, 1.0, 1.0); shieldGroup.add(shield);
const edges = new THREE.EdgesGeometry(shieldGeometry);
const outline = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x64eaff, transparent: true, opacity: 0.85 }));
outline.scale.copy(shield.scale); shieldGroup.add(outline);
const emblem = new THREE.Group();
const emblemShape = new THREE.Shape();
emblemShape.moveTo(0, 0.48); emblemShape.lineTo(0.39, 0.30); emblemShape.lineTo(0.32, -0.10); emblemShape.lineTo(0, -0.43); emblemShape.lineTo(-0.32, -0.10); emblemShape.lineTo(-0.39, 0.30); emblemShape.closePath();
const emblemMesh = new THREE.Mesh(new THREE.ShapeGeometry(emblemShape), new THREE.MeshBasicMaterial({ color: 0x63eaff, side: THREE.DoubleSide }));
emblemMesh.position.z = 0.32; emblem.add(emblemMesh);
const checkPoints = [ new THREE.Vector3(-0.17, 0.00, 0.36), new THREE.Vector3(-0.035, -0.15, 0.36), new THREE.Vector3(0.20, 0.17, 0.36) ];
const checkCurve = new THREE.CatmullRomCurve3(checkPoints);
const check = new THREE.Mesh(new THREE.TubeGeometry(checkCurve, 20, 0.035, 8, false), new THREE.MeshBasicMaterial({ color: 0x10162d }));
emblem.add(check); shieldGroup.add(emblem);
function createRing(radius, color, rotationX, rotationY) {
    const geometry = new THREE.TorusGeometry(radius, 0.009, 8, 150);
    const material = new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.55 });
    const ring = new THREE.Mesh(geometry, material); ring.rotation.x = rotationX; ring.rotation.y = rotationY;
    shieldGroup.add(ring); return ring;
}
const ring1 = createRing(1.85, 0x00dfff, 1.15, 0.2);
const ring2 = createRing(2.05, 0x9560ff, 0.8, 1.0);
const ring3 = createRing(1.65, 0x58caff, 1.7, 0.3);
const particleCount = 450;
const particlePositions = new Float32Array(particleCount * 3);
for (let i = 0; i < particleCount; i++) {
    particlePositions[i * 3] = (Math.random() - 0.5) * 11;
    particlePositions[i * 3 + 1] = (Math.random() - 0.5) * 6;
    particlePositions[i * 3 + 2] = (Math.random() - 0.5) * 4;
}
const particleGeometry = new THREE.BufferGeometry();
particleGeometry.setAttribute("position", new THREE.BufferAttribute(particlePositions, 3));
const particleMaterial = new THREE.PointsMaterial({ color: 0x7a9cff, size: 0.018, transparent: true, opacity: 0.65 });
const particles = new THREE.Points(particleGeometry, particleMaterial); scene.add(particles);
const glow = new THREE.Mesh(new THREE.CircleGeometry(2.3, 64), new THREE.MeshBasicMaterial({ color: 0x5533bb, transparent: true, opacity: 0.10, depthWrite: false }));
glow.position.set(2.65, 0, -1.5); scene.add(glow);
let mouseX = 0; let mouseY = 0;
container.addEventListener("pointermove", (event) => {
    const rect = container.getBoundingClientRect();
    mouseX = ((event.clientX - rect.left) / rect.width - 0.5) * 2;
    mouseY = ((event.clientY - rect.top) / rect.height - 0.5) * 2;
});
const clock = new THREE.Clock();
function animate() {
    requestAnimationFrame(animate);
    const time = clock.getElapsedTime();
    shieldGroup.rotation.y += (mouseX * 0.30 - shieldGroup.rotation.y) * 0.035;
    shieldGroup.rotation.x += (-mouseY * 0.20 - shieldGroup.rotation.x) * 0.035;
    shieldGroup.position.y = 0.05 + Math.sin(time * 1.1) * 0.10;
    ring1.rotation.z += 0.002; ring2.rotation.z -= 0.003; ring3.rotation.z += 0.0015;
    particles.rotation.y = time * 0.018; particles.rotation.x = Math.sin(time * 0.15) * 0.05;
    const pulse = 0.35 + Math.sin(time * 2) * 0.15;
    shieldMaterial.emissiveIntensity = pulse;
    renderer.render(scene, camera);
}
animate();
const resizeObserver = new ResizeObserver(() => {
    const width = container.clientWidth; const height = container.clientHeight;
    camera.aspect = width / height; camera.updateProjectionMatrix();
    renderer.setSize(width, height);
});
resizeObserver.observe(container);
</script>
</body>
</html>
"""

components.html(hero_html, height=480, scrolling=False)

# ============================================================
# 5. MAIN UI (Tabs & Logic)
# ============================================================
st.markdown('<div class="glass-panel">', unsafe_allow_html=True)

tab_detect, tab_email, tab_db = st.tabs(["⚡ Threat Scanner", "📧 Live Email", "📊 Cloud Database"])

with tab_detect:
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🎲 Pull Random Threat", use_container_width=True): st.session_state.sms_input = get_random_message("SPAM")
    with col_btn2:
        if st.button("💬 Pull Safe Message", use_container_width=True): st.session_state.sms_input = get_random_message("NOT SPAM")
            
    sms = st.text_area("MESSAGE TO ANALYZE", key="sms_input", height=120, placeholder="Paste or type a message here...")
    check = st.button("🚀 Initiate Scan", type="primary", use_container_width=True)
    
    if check and sms.strip():
        skeleton = st.empty()
        skeleton.markdown('<div style="height:80px; border-radius:20px; background:linear-gradient(90deg, rgba(255,255,255,0.03) 25%, rgba(255,255,255,0.08) 50%, rgba(255,255,255,0.03) 75%); background-size:200% 100%; animation:shimmer 1.5s infinite; margin-top:1.5rem;"></div><style>@keyframes shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}</style>', unsafe_allow_html=True)
        time.sleep(0.5)
        
        prediction = model.predict([sms])[0]
        proba = model.predict_proba([sms])[0]
        spam_prob = float(proba[classes.index("SPAM")])
        ham_prob = float(proba[classes.index("NOT SPAM")])
        st.session_state.history.insert(0, {"text": sms.strip(), "label": prediction})
        
        skeleton.empty()

        if prediction == "SPAM":
            st.markdown(f'<div class="result-card spam"><div style="font-size:3rem;">🚨</div><div><p style="font-size:1.8rem;font-weight:900;color:#F43F5E;margin:0;">Threat Detected</p><p style="margin:0;color:#CBD5E1;">This message exhibits high-risk spam characteristics.</p></div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card ham"><div style="font-size:3rem;">🛡️</div><div><p style="font-size:1.8rem;font-weight:900;color:#00DFFF;margin:0;">Secure (Not Spam)</p><p style="margin:0;color:#CBD5E1;">No malicious patterns detected in this message.</p></div></div>', unsafe_allow_html=True)

        # Fixed HTML string without blank lines
        st.markdown(f"""<div style="margin-top:1.5rem; padding:1.5rem; background:rgba(0,0,0,0.2); border-radius:20px; border:1px solid rgba(255,255,255,0.05);">
<div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem;"><span>Spam Probability</span><span style="color:#F43F5E;">{spam_prob*100:.1f}%</span></div>
<div class="bar-track"><div class="bar-fill spam" style="width:{spam_prob*100:.1f}%; height:100%;"></div></div>
<div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; margin-bottom:0.5rem; margin-top:1rem;"><span>Safe Probability</span><span style="color:#00DFFF;">{ham_prob*100:.1f}%</span></div>
<div class="bar-track"><div class="bar-fill ham" style="width:{ham_prob*100:.1f}%; height:100%;"></div></div>
</div>""", unsafe_allow_html=True)

with tab_email:
    st.markdown("<p style='color:rgba(255,255,255,0.6);'>Connect your Gmail or Outlook inbox to classify live emails securely.</p>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        email_provider = st.selectbox("Provider", ["Gmail", "Outlook"])
        email_user = st.text_input("Email Address")
    with col2:
        email_pass = st.text_input("App Password", type="password")
        num_emails = st.number_input("Emails to fetch", 1, 10, 5)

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

                    if latest_email_ids:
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
                                        st.markdown(f'<div class="result-card spam" style="padding:1rem;"><div style="font-size:1.5rem;">🚨</div><div><p style="margin:0; font-weight:700; color:#F43F5E;">SPAM: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                                    else:
                                        st.markdown(f'<div class="result-card ham" style="padding:1rem;"><div style="font-size:1.5rem;">🛡️</div><div><p style="margin:0; font-weight:700; color:#00DFFF;">SAFE: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                    mail.logout()
                except Exception as e:
                    st.error(f"Error: {e}")

with tab_db:
    col1, col2 = st.columns([1.5, 1])
    with col1:
        st.markdown("<h3 style='color:#fff;'>Continuous Learning</h3>", unsafe_allow_html=True)
        new_msg = st.text_area("Inject New Training Data:", placeholder="Type a new message pattern here...")
        new_label = st.selectbox("Classification:", ["SPAM", "NOT SPAM"])
        if st.button("💾 Save & Retrain AI", type="primary"):
            if new_msg.strip():
                with engine.connect() as conn:
                    conn.execute(text("INSERT INTO messages (label, message) VALUES (:l, :m)"), {"l": new_label, "m": new_msg.strip()})
                    conn.commit()
                st.cache_resource.clear()
                st.success(f"Stored as {new_label}. AI Retrained!")
                time.sleep(1)
                st.rerun()
    with col2:
        st.markdown("<h3 style='color:#fff;'>Cloud Stats</h3>", unsafe_allow_html=True)
        with engine.connect() as conn:
            s_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='SPAM'")).scalar()
            h_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='NOT SPAM'")).scalar()
        
        st.markdown(f"""
            <div style="background:rgba(0,0,0,0.2); border-radius:16px; padding:1.5rem; border:1px solid rgba(255,255,255,0.05);">
                <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>Total Records</span> <b style="color:#FFF;">{total_db_messages:,}</b></p>
                <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>Spam Records</span> <b style="color:#F43F5E;">{s_count:,}</b></p>
                <p style="display:flex; justify-content:space-between;"><span>Safe Records</span> <b style="color:#00DFFF;">{h_count:,}</b></p>
            </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)