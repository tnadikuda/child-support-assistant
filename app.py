import streamlit as st
from groq import Groq
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import io
import os
from guidelines import GUIDELINES

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Child Support Case Assistant",
    page_icon="⚖️",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .header-box {
        background: linear-gradient(135deg, #003087 0%, #0052cc 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .header-box h1 { color: white; margin: 0; font-size: 1.8rem; }
    .header-box p { color: #cce0ff; margin: 0.3rem 0 0 0; font-size: 0.95rem; }
    .source-box {
        background: #eef4ff;
        border-left: 4px solid #003087;
        padding: 0.8rem 1rem;
        border-radius: 0 6px 6px 0;
        margin-top: 0.5rem;
        font-size: 0.85rem;
        color: #444;
    }
    .disclaimer {
        background: #fff8e1;
        border: 1px solid #ffc107;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        font-size: 0.8rem;
        color: #856404;
        margin-bottom: 1rem;
    }
    .doc-badge {
        background: #e8f5e9;
        border: 1px solid #4caf50;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        color: #2e7d32;
        display: inline-block;
        margin: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1>⚖️ Child Support Case Assistant</h1>
    <p>AI-powered guidance grounded in Arkansas Child Support Guidelines · For caseworker use only</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This tool provides guidance based on loaded policy documents only.
    It does not constitute legal advice. All determinations must be reviewed by a qualified caseworker or attorney.
</div>
""", unsafe_allow_html=True)

# ── Groq client ───────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
try:
    GROQ_API_KEY = GROQ_API_KEY or st.secrets["GROQ_API_KEY"]
except Exception:
    pass

client = Groq(api_key=GROQ_API_KEY)

# ── RAG: build knowledge base ─────────────────────────────────────
@st.cache_resource
def build_knowledge_base(extra_text=""):
    full_text = GUIDELINES + "\n\n" + extra_text
    sentences = [s.strip() for s in full_text.split("\n") if len(s.strip()) > 40]
    chunks = []
    for i in range(0, len(sentences), 4):
        chunk = " ".join(sentences[i:i + 8])
        if chunk:
            chunks.append(chunk)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(chunks)
    return chunks, vectorizer, matrix

def retrieve(query, chunks, vectorizer, matrix, top_k=5):
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_idx if scores[i] > 0.01]

def ask(question, context_chunks):
    context = "\n\n".join(context_chunks)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a child support caseworker assistant for a state government agency. "
                "Answer questions accurately based ONLY on the provided policy context. "
                "When doing calculations, show your step-by-step work clearly. "
                "If the context does not contain enough information, say so. "
                "Be professional, concise, and precise."
            )
        },
        {
            "role": "user",
            "content": f"POLICY CONTEXT:\n{context}\n\nCASEWORKER QUESTION:\n{question}"
        }
    ]
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.2,
        max_tokens=1024
    )
    return response.choices[0].message.content

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 Loaded Documents")
    st.markdown('<span class="doc-badge">✓ AR Child Support Guidelines (Admin Order 10)</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ➕ Upload Additional Policy Document")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

    extra_text = ""
    if uploaded:
        reader = PyPDF2.PdfReader(io.BytesIO(uploaded.read()))
        extra_text = " ".join(page.extract_text() or "" for page in reader.pages)
        st.markdown(f'<span class="doc-badge">✓ {uploaded.name}</span>', unsafe_allow_html=True)
        st.success(f"Loaded {len(reader.pages)} pages")

    st.markdown("---")
    st.markdown("### 💡 Sample Questions")
    samples = [
        "Calculate support: father earns $4,000/month, mother earns $2,500/month, 1 child, standard visitation",
        "What counts as gross income for child support purposes?",
        "How does 50/50 shared custody affect the support calculation?",
        "Can support be modified if a parent loses their job?",
        "What happens if a parent doesn't pay child support?",
        "When does child support end in Arkansas?",
    ]
    for s in samples:
        if st.button(s, key=s, use_container_width=True):
            st.session_state.prefill = s

    st.markdown("---")
    st.markdown("**Built by Tejasvi Nadikuda**")
    st.markdown("RAG · Groq LLaMA 3.3 · Streamlit · AWS-ready")

# ── Build KB ──────────────────────────────────────────────────────
chunks, vectorizer, matrix = build_knowledge_base(extra_text)

# ── Chat state ────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "prefill" not in st.session_state:
    st.session_state.prefill = ""

# ── Layout ────────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 💬 Ask a Question")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📄 Policy sources used"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f'<div class="source-box"><strong>Source {i}:</strong> {src[:300]}...</div>', unsafe_allow_html=True)

    prefill_val = st.session_state.prefill
    st.session_state.prefill = ""

    question = st.chat_input("Ask about child support guidelines, calculations, enforcement...")

    if prefill_val and not question:
        question = prefill_val

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching guidelines and generating response..."):
                sources = retrieve(question, chunks, vectorizer, matrix)
                answer = ask(question, sources)
            st.markdown(answer)
            with st.expander("📄 Policy sources used"):
                for i, src in enumerate(sources, 1):
                    st.markdown(f'<div class="source-box"><strong>Source {i}:</strong> {src[:300]}...</div>', unsafe_allow_html=True)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })

with col2:
    st.markdown("### 🧮 Quick Calculator")
    st.markdown("Estimate monthly support obligation")

    with st.form("calculator"):
        p1_income = st.number_input("Parent 1 income ($/mo)", min_value=0, value=3000, step=100)
        p2_income = st.number_input("Parent 2 income ($/mo)", min_value=0, value=2000, step=100)
        num_children = st.selectbox("Number of children", [1, 2, 3, 4])
        custody = st.selectbox("Custody type", [
            "Standard (non-custodial < 10 overnights/mo)",
            "Extended (10-14 overnights/mo)",
            "Shared 50/50 (15+ overnights/mo)"
        ])
        childcare = st.number_input("Monthly childcare cost ($)", min_value=0, value=0, step=50)
        insurance = st.number_input("Monthly health insurance ($)", min_value=0, value=0, step=25)
        submitted = st.form_submit_button("Calculate", use_container_width=True)

    if submitted:
        schedule = {
            1: {1000:175,1500:252,2000:328,2500:398,3000:462,3500:523,4000:581,4500:636,5000:688,6000:784,7000:872,8000:955,9000:1033,10000:1107},
            2: {1000:249,1500:359,2000:467,2500:566,3000:658,3500:744,4000:827,4500:905,5000:980,6000:1116,7000:1241,8000:1360,9000:1471,10000:1576},
            3: {1000:298,1500:431,2000:560,2500:679,3000:789,3500:892,4000:991,4500:1086,5000:1175,6000:1338,7000:1489,8000:1630,9000:1764,10000:1890},
            4: {1000:330,1500:477,2000:621,2500:752,3000:874,3500:989,4000:1099,4500:1203,5000:1302,6000:1483,7000:1650,8000:1807,9000:1955,10000:2094},
        }
        combined = p1_income + p2_income
        tbl = schedule[num_children]
        keys = sorted(tbl.keys())
        if combined <= keys[0]:
            bcso = tbl[keys[0]]
        elif combined >= keys[-1]:
            bcso = tbl[keys[-1]] + int((combined - keys[-1]) / 1000 * 55 * num_children)
        else:
            bcso = tbl[keys[0]]
            for i in range(len(keys) - 1):
                if keys[i] <= combined <= keys[i + 1]:
                    ratio = (combined - keys[i]) / (keys[i + 1] - keys[i])
                    bcso = int(tbl[keys[i]] + ratio * (tbl[keys[i + 1]] - tbl[keys[i]]))
                    break

        total_pool = bcso + childcare + insurance
        p1_share = p1_income / combined if combined > 0 else 0.5
        p2_share = p2_income / combined if combined > 0 else 0.5
        p1_obligation = total_pool * p1_share
        p2_obligation = total_pool * p2_share

        if "50/50" in custody:
            net = abs(p1_obligation - p2_obligation) * 0.75
        elif "Extended" in custody:
            net = min(p1_obligation, p2_obligation) * 0.90
        else:
            net = min(p1_obligation, p2_obligation)

        st.markdown("---")
        st.metric("Combined Monthly Income", f"${combined:,.0f}")
        st.metric("Base Child Support (BCSO)", f"${bcso:,.0f}/mo")
        st.metric("Total Obligation Pool", f"${total_pool:,.0f}/mo")
        st.markdown("---")
        higher = "Parent 1" if p1_obligation >= p2_obligation else "Parent 2"
        st.metric(f"Est. Payment ({higher} pays)", f"${net:,.0f}/mo")
        st.caption("Estimate only — verify with official guidelines.")

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.8rem'>"
    "Child Support Case Assistant · Groq LLaMA 3.3 · RAG-powered · "
    "Arkansas Admin Order No. 10 · "
    "<a href='https://github.com/tnadikuda' target='_blank'>github.com/tnadikuda</a>"
    "</div>",
    unsafe_allow_html=True
)
