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
    page_title="Aegis | Cyber Defense Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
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
# 2. THE FULL-SCREEN 3D ENVIRONMENT (Three.js Background)
# ============================================================
# This creates a fixed, full-screen 3D scene behind the Streamlit UI.
three_js_background = r"""
<!DOCTYPE html>
<html>
<head>
<style>
    body { margin: 0; overflow: hidden; background-color: #050510; }
    canvas { display: block; position: fixed; top: 0; left: 0; z-index: -1; }
</style>
</head>
<body>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x050510, 0.02);
    
    const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.set(0, 3, 8);
    
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    document.body.appendChild(renderer.domElement);

    // 1. Cyber Grid Floor
    const gridHelper = new THREE.GridHelper(100, 100, 0x00e5ff, 0x1a1a3a);
    gridHelper.position.y = -3;
    scene.add(gridHelper);

    // 2. Glowing Concentric Rings
    const ringGeo = new THREE.RingGeometry(2, 2.05, 64);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff, side: THREE.DoubleSide, transparent: true, opacity: 0.5 });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -2.9;
    scene.add(ring);

    const ring2Geo = new THREE.RingGeometry(3.5, 3.53, 64);
    const ring2Mat = new THREE.MeshBasicMaterial({ color: 0x8b5cf6, side: THREE.DoubleSide, transparent: true, opacity: 0.3 });
    const ring2 = new THREE.Mesh(ring2Geo, ring2Mat);
    ring2.rotation.x = -Math.PI / 2;
    ring2.position.y = -2.9;
    scene.add(ring2);

    // 3. Central 3D Wireframe Shield
    const shieldGroup = new THREE.Group();
    scene.add(shieldGroup);

    const shape = new THREE.Shape();
    shape.moveTo(0, 2);
    shape.bezierCurveTo(1.5, 2, 2, 1, 2, 0);
    shape.bezierCurveTo(2, -1.5, 1, -2.5, 0, -3);
    shape.bezierCurveTo(-1, -2.5, -2, -1.5, -2, 0);
    shape.bezierCurveTo(-2, 1, -1.5, 2, 0, 2);

    const extrudeSettings = { depth: 0.5, bevelEnabled: true, bevelSegments: 2, steps: 2, bevelSize: 0.1, bevelThickness: 0.1 };
    const geometry = new THREE.ExtrudeGeometry(shape, extrudeSettings);
    geometry.center();

    // Wireframe material
    const edges = new THREE.EdgesGeometry(geometry);
    const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x00e5ff, linewidth: 2, transparent: true, opacity: 0.8 }));
    shieldGroup.add(line);

    // Inner glowing core
    const coreGeo = new THREE.IcosahedronGeometry(0.8, 1);
    const coreMat = new THREE.MeshBasicMaterial({ color: 0x8b5cf6, wireframe: true, transparent: true, opacity: 0.6 });
    const core = new THREE.Mesh(coreGeo, coreMat);
    shieldGroup.add(core);

    shieldGroup.position.y = 0.5;

    // 4. Floating Particles (Matrix Dust)
    const particlesGeo = new THREE.BufferGeometry();
    const particlesCount = 700;
    const posArray = new Float32Array(particlesCount * 3);
    for(let i = 0; i < particlesCount * 3; i++) {
        posArray[i] = (Math.random() - 0.5) * 50;
    }
    particlesGeo.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
    const particlesMat = new THREE.PointsMaterial({ size: 0.05, color: 0x00e5ff, transparent: true, opacity: 0.8 });
    const particles = new THREE.Points(particlesGeo, particlesMat);
    scene.add(particles);

    // Mouse Interaction
    let mouseX = 0; let mouseY = 0;
    document.addEventListener('mousemove', (e) => {
        mouseX = (e.clientX / window.innerWidth) - 0.5;
        mouseY = (e.clientY / window.innerHeight) - 0.5;
    });

    const clock = new THREE.Clock();

    function animate() {
        requestAnimationFrame(animate);
        const t = clock.getElapsedTime();

        // Rotate shield
        shieldGroup.rotation.y = Math.sin(t * 0.5) * 0.2 + (mouseX * 0.5);
        shieldGroup.rotation.x = Math.cos(t * 0.3) * 0.1 + (mouseY * 0.3);
        
        // Pulse core
        core.rotation.y += 0.01;
        core.rotation.x += 0.005;
        const scale = 1 + Math.sin(t * 3) * 0.05;
        core.scale.set(scale, scale, scale);

        // Move rings
        ring.rotation.z += 0.002;
        ring2.rotation.z -= 0.001;

        // Drift particles
        particles.rotation.y = t * 0.02;
        particles.rotation.x = t * 0.01;

        renderer.render(scene, camera);
    }
    animate();

    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
</script>
</body>
</html>
"""

# Render the 3D Background
components.html(three_js_background, height=0, width=0)

# ============================================================
# 3. HOLOGRAPHIC HUD CSS (Overlays Streamlit on the 3D Scene)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@500;600;700&display=swap');

/* Hide standard Streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="collapsedControl"] { display: none; }

/* Make Streamlit transparent so 3D shows through */
.stApp {
    background: transparent !important;
    font-family: 'Rajdhani', sans-serif;
    color: #E2E8F0;
}
.block-container { padding-top: 4rem !important; max-width: 1000px !important; }

/* HUD Typography */
h1, h2, h3 { font-family: 'Share Tech Mono', monospace; color: #00E5FF; text-transform: uppercase; letter-spacing: 2px; }

/* Glassmorphism Panels */
.hud-panel {
    background: rgba(10, 15, 30, 0.6);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(0, 229, 255, 0.2);
    border-radius: 12px;
    padding: 2rem;
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.1), inset 0 0 20px rgba(0, 229, 255, 0.05);
    position: relative;
    z-index: 10;
    margin-bottom: 2rem;
}

/* Decorative corners on panels */
.hud-panel::before, .hud-panel::after {
    content: ''; position: absolute; width: 15px; height: 15px; border: 2px solid #00E5FF; pointer-events: none;
}
.hud-panel::before { top: -1px; left: -1px; border-right: none; border-bottom: none; }
.hud-panel::after { bottom: -1px; right: -1px; border-left: none; border-top: none; }

/* Inputs */
[data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input {
    background: rgba(0, 0, 0, 0.6) !important;
    color: #00E5FF !important;
    border: 1px solid rgba(0, 229, 255, 0.3) !important;
    border-radius: 6px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1rem !important;
    padding: 1rem !important;
    transition: all 0.3s ease !important;
}
[data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
    border-color: #00E5FF !important;
    box-shadow: 0 0 15px rgba(0, 229, 255, 0.4) !important;
}

/* Buttons */
div.stButton > button {
    background: rgba(0, 229, 255, 0.1) !important;
    color: #00E5FF !important;
    border: 1px solid #00E5FF !important;
    border-radius: 6px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    padding: 0.8rem 1.5rem !important;
    transition: all 0.3s ease !important;
}
div.stButton > button:hover {
    background: #00E5FF !important;
    color: #000 !important;
    box-shadow: 0 0 20px rgba(0, 229, 255, 0.6) !important;
}
div.stButton > button[kind="primary"] {
    background: #00E5FF !important;
    color: #000 !important;
    box-shadow: 0 0 15px rgba(0, 229, 255, 0.4) !important;
}
div.stButton > button[kind="primary"]:hover {
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.8) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1rem; background: transparent; border-bottom: 1px solid rgba(0,229,255,0.2); }
.stTabs [data-baseweb="tab"] { color: #64748B; font-family: 'Share Tech Mono', monospace; font-size: 1.1rem; padding: 1rem; border: none; transition: all 0.3s; }
.stTabs [aria-selected="true"] { color: #00E5FF !important; border-bottom: 2px solid #00E5FF !important; text-shadow: 0 0 10px #00E5FF; }

/* Result Cards */
.result-card {
    padding: 1.5rem; border-radius: 8px; margin-top: 1rem; display: flex; align-items: center; gap: 1.5rem;
    border-left: 4px solid; animation: slideIn 0.4s ease;
}
@keyframes slideIn { from { opacity: 0; transform: translateX(-20px); } to { opacity: 1; transform: translateX(0); } }

.result-card.spam { background: rgba(255, 0, 85, 0.1); border-color: #FF0055; box-shadow: inset 0 0 20px rgba(255, 0, 85, 0.1); }
.result-card.ham { background: rgba(0, 229, 255, 0.1); border-color: #00E5FF; box-shadow: inset 0 0 20px rgba(0, 229, 255, 0.1); }

.result-card h4 { margin: 0; font-family: 'Share Tech Mono', monospace; font-size: 1.5rem; }
.result-card.spam h4 { color: #FF0055; text-shadow: 0 0 10px rgba(255,0,85,0.5); }
.result-card.ham h4 { color: #00E5FF; text-shadow: 0 0 10px rgba(0,229,255,0.5); }

/* Bars */
.bar-track { background: rgba(255,255,255,0.1); height: 8px; border-radius: 4px; overflow: hidden; margin-bottom: 1rem; }
.bar-fill.spam { background: #FF0055; box-shadow: 0 0 10px #FF0055; }
.bar-fill.ham { background: #00E5FF; box-shadow: 0 0 10px #00E5FF; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(5, 5, 16, 0.8) !important;
    backdrop-filter: blur(10px);
    border-right: 1px solid rgba(0, 229, 255, 0.2);
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 4. SIDEBAR HUD
# ============================================================
with st.sidebar:
    st.markdown("<h3 style='color:#00E5FF;'>// SYSTEM CORE</h3>", unsafe_allow_html=True)
    st.markdown('<p style="color:#00E5FF;font-size:0.8rem;font-weight:700;letter-spacing:0.1em;font-family:\'Share Tech Mono\';">> CONNECTION: SECURE</p>', unsafe_allow_html=True)
    
    total = len(st.session_state.history)
    spam_ct = sum(1 for h in st.session_state.history if h["label"] == "SPAM")
    
    st.markdown(f"""
    <div class="hud-panel" style="padding: 1rem; margin-bottom: 1rem;">
        <p style="margin:0; color:#64748B; font-family:'Share Tech Mono'; font-size:0.8rem;">TOTAL SCANS</p>
        <p style="margin:0; color:#FFF; font-family:'Share Tech Mono'; font-size:2rem;">{total}</p>
    </div>
    <div class="hud-panel" style="padding: 1rem; margin-bottom: 1rem; border-color: rgba(255,0,85,0.3);">
        <p style="margin:0; color:#64748B; font-family:'Share Tech Mono'; font-size:0.8rem;">THREATS FOUND</p>
        <p style="margin:0; color:#FF0055; font-family:'Share Tech Mono'; font-size:2rem;">{spam_ct}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<p style='font-family:\"Share Tech Mono\"; color:#64748B; font-size:0.8rem;'>DATABASE: SUPABASE</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='font-family:\"Share Tech Mono\"; color:#64748B; font-size:0.8rem;'>RECORDS: {total_db_messages:,}</p>", unsafe_allow_html=True)
    
    if st.button("CLEAR LOGS", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# ============================================================
# 5. MAIN HUD UI
# ============================================================
st.markdown("<h1 style='text-align:center; font-size:3rem; margin-bottom:0;'>AEGIS DEFENSE</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#8B5CF6; font-family:\"Share Tech Mono\"; letter-spacing:2px; margin-bottom:2rem;'>> NEURAL NETWORK THREAT ANALYSIS ACTIVE</p>", unsafe_allow_html=True)

# Main Glass Panel
st.markdown('<div class="hud-panel">', unsafe_allow_html=True)

tab_detect, tab_email, tab_db = st.tabs(["[ THREAT SCANNER ]", "[ LIVE EMAIL ]", "[ CLOUD DATABASE ]"])

with tab_detect:
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("LOAD RANDOM THREAT", use_container_width=True): st.session_state.sms_input = get_random_message("SPAM")
    with col_btn2:
        if st.button("LOAD SAFE MESSAGE", use_container_width=True): st.session_state.sms_input = get_random_message("NOT SPAM")
            
    sms = st.text_area("MESSAGE PAYLOAD TO ANALYZE", key="sms_input", height=120, placeholder="> PASTE MESSAGE HERE...")
    check = st.button("INITIATE SCAN", type="primary", use_container_width=True)
    
    if check and sms.strip():
        # Skeleton Loader
        skeleton = st.empty()
        skeleton.markdown('<div style="height:80px; border-radius:8px; background:linear-gradient(90deg, rgba(0,229,255,0.05) 25%, rgba(0,229,255,0.1) 50%, rgba(0,229,255,0.05) 75%); background-size:200% 100%; animation:shimmer 1.5s infinite; margin-top:1.5rem;"></div><style>@keyframes shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}</style>', unsafe_allow_html=True)
        time.sleep(0.5)
        
        prediction = model.predict([sms])[0]
        proba = model.predict_proba([sms])[0]
        spam_prob = float(proba[classes.index("SPAM")])
        ham_prob = float(proba[classes.index("NOT SPAM")])
        st.session_state.history.insert(0, {"text": sms.strip(), "label": prediction})
        
        skeleton.empty()

        if prediction == "SPAM":
            st.markdown(f'<div class="result-card spam"><div style="font-size:2.5rem;">⚠️</div><div><h4>THREAT DETECTED</h4><p style="margin:0; color:#CBD5E1;">This message exhibits high-risk spam characteristics.</p></div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-card ham"><div style="font-size:2.5rem;">🛡️</div><div><h4>SECURE (NOT SPAM)</h4><p style="margin:0; color:#CBD5E1;">No malicious patterns detected in this payload.</p></div></div>', unsafe_allow_html=True)

        st.markdown(f"""<div style="margin-top:1.5rem; padding:1.5rem; background:rgba(0,0,0,0.4); border-radius:8px; border:1px solid rgba(0,229,255,0.1);">
<div style="display:flex; justify-content:space-between; font-size:0.9rem; font-family:'Share Tech Mono'; font-weight:600; margin-bottom:0.5rem;"><span>SPAM PROBABILITY</span><span style="color:#FF0055;">{spam_prob*100:.1f}%</span></div>
<div class="bar-track"><div class="bar-fill spam" style="width:{spam_prob*100:.1f}%; height:100%;"></div></div>
<div style="display:flex; justify-content:space-between; font-size:0.9rem; font-family:'Share Tech Mono'; font-weight:600; margin-bottom:0.5rem; margin-top:1rem;"><span>SAFE PROBABILITY</span><span style="color:#00E5FF;">{ham_prob*100:.1f}%</span></div>
<div class="bar-track"><div class="bar-fill ham" style="width:{ham_prob*100:.1f}%; height:100%;"></div></div>
</div>""", unsafe_allow_html=True)

with tab_email:
    st.markdown("<p style='color:#64748B; font-family:\"Share Tech Mono\";'>CONNECT SECURE IMAP INBOX</p>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        email_provider = st.selectbox("PROVIDER", ["Gmail", "Outlook"])
        email_user = st.text_input("EMAIL ADDRESS")
    with col2:
        email_pass = st.text_input("APP PASSWORD", type="password")
        num_emails = st.number_input("EMAILS TO FETCH", 1, 10, 5)

    if st.button("FETCH & ANALYZE", type="primary", use_container_width=True):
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
                                        st.markdown(f'<div class="result-card spam" style="padding:1rem;"><div style="font-size:1.5rem;">🚨</div><div><p style="margin:0; font-family:\'Share Tech Mono\'; color:#FF0055;">SPAM: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                                    else:
                                        st.markdown(f'<div class="result-card ham" style="padding:1rem;"><div style="font-size:1.5rem;">🛡️</div><div><p style="margin:0; font-family:\'Share Tech Mono\'; color:#00E5FF;">SAFE: {subject}</p><p style="margin:0; font-size:0.85rem; color:#94A3B8;">{snippet}...</p></div></div>', unsafe_allow_html=True)
                    mail.logout()
                except Exception as e:
                    st.error(f"Error: {e}")

with tab_db:
    col1, col2 = st.columns([1.5, 1])
    with col1:
        st.markdown("<h3 style='color:#00E5FF; font-family:\"Share Tech Mono\";'>// CONTINUOUS LEARNING</h3>", unsafe_allow_html=True)
        new_msg = st.text_area("INJECT NEW TRAINING DATA:")
        new_label = st.selectbox("CLASSIFICATION:", ["SPAM", "NOT SPAM"])
        if st.button("SAVE & RETRAIN AI", type="primary"):
            if new_msg.strip():
                with engine.connect() as conn:
                    conn.execute(text("INSERT INTO messages (label, message) VALUES (:l, :m)"), {"l": new_label, "m": new_msg.strip()})
                    conn.commit()
                st.cache_resource.clear()
                st.success(f"Stored as {new_label}. AI Retrained!")
                time.sleep(1)
                st.rerun()
    with col2:
        st.markdown("<h3 style='color:#00E5FF; font-family:\"Share Tech Mono\";'>// DATABASE STATS</h3>", unsafe_allow_html=True)
        with engine.connect() as conn:
            s_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='SPAM'")).scalar()
            h_count = conn.execute(text("SELECT COUNT(*) FROM messages WHERE label='NOT SPAM'")).scalar()
        
        st.markdown(f"""
            <div style="background:rgba(0,0,0,0.4); border-radius:8px; padding:1.5rem; border:1px solid rgba(0,229,255,0.2); font-family:'Share Tech Mono';">
                <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>TOTAL ROWS</span> <b style="color:#FFF;">{total_db_messages:,}</b></p>
                <p style="display:flex; justify-content:space-between; margin-bottom:0.8rem;"><span>SPAM ROWS</span> <b style="color:#FF0055;">{s_count:,}</b></p>
                <p style="display:flex; justify-content:space-between;"><span>SAFE ROWS</span> <b style="color:#00E5FF;">{h_count:,}</b></p>
            </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)