import streamlit as st
from llama_cpp import Llama
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.units import inch
from io import BytesIO
from datetime import datetime

# ==============================
# 💬 SESSION STATE
# ==============================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==============================
# 🔧 CONFIG
# ==============================
MODEL_PATH = r"D:\llama.cpp\models\gemma-4-E4B-it-Q4_K_M.gguf"

@st.cache_resource
def load_model():
    return Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_threads=8
    )

llm = load_model()

# ==============================
# 📄 PDF GENERATION
# ==============================
def generate_pdf(messages):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch
    )

    story = []
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        alignment=1,
        textColor='#0066cc'
    )

    story.append(Paragraph("🧠 Local AI Chat Export", title_style))
    story.append(
        Paragraph(
            f"<i>{datetime.now().strftime('%Y-%m-%d %H:%M')}</i>",
            styles['Normal']
        )
    )
    story.append(Spacer(1, 0.3 * inch))

    for msg in messages:
        role = "You" if msg["role"] == "user" else "Bot"
        story.append(Paragraph(f"<b>{role}:</b> {msg['content']}", styles['Normal']))
        story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ==============================
# 🧠 PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Local AI Chatbot",
    page_icon="🧠",
    layout="wide"
)

# ==============================
# 🎨 MODERN UI CSS
# ==============================
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    max-width: 900px;
    padding-top: 2rem;
}
[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 10px;
}
[data-testid="stChatMessage"][aria-label="user"] {
    background-color: #1f6feb;
    color: white;
}
[data-testid="stChatMessage"][aria-label="assistant"] {
    background-color: #161b22;
    border: 1px solid #30363d;
}
[data-testid="stChatInput"] {
    position: fixed;
    bottom: 20px;
    width: 60%;
    left: 50%;
    transform: translateX(-50%);
}
section[data-testid="stSidebar"] {
    background-color: #161b22;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# 🎛️ SIDEBAR
# ==============================
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    temperature = st.slider("Temperature", 0.1, 1.0, 0.7)
    max_tokens = st.slider("Max Tokens", 50, 2000, 200)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🗑️ Clear"):
            st.session_state.messages = []
            st.rerun()

    with col2:
        if st.session_state.messages:
            pdf_buffer = generate_pdf(st.session_state.messages)
            st.download_button(
                "📄 Export",
                pdf_buffer,
                file_name=f"chat_{datetime.now().strftime('%H%M%S')}.pdf"
            )

# ==============================
# 🧠 SYSTEM PROMPT
# ==============================
SYSTEM_PROMPT = "You are a helpful, intelligent assistant."
MAX_HISTORY = 6

# ==============================
# 🌈 HEADER
# ==============================
st.markdown("""
<div style="
    background: linear-gradient(90deg, #1f6feb, #238636);
    padding: 10px;
    border-radius: 10px;
    margin-bottom: 20px;">
</div>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style='text-align: center; color: #58a6ff;'>🧠 Local Gemma AI</h1>
<p style='text-align: center; color: gray;'>Private • Offline • Fast ⚡</p>
""", unsafe_allow_html=True)

# ==============================
# 💬 CHAT DISPLAY
# ==============================
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])

# ==============================
# 🧾 INPUT
# ==============================
user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # Prompt building
    history = st.session_state.messages[-MAX_HISTORY:]
    prompt = f"System: {SYSTEM_PROMPT}\n"

    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        prompt += f"{role}: {msg['content']}\n"

    prompt += "Assistant:"

    # Response
    with st.chat_message("assistant", avatar="🤖"):
        placeholder = st.empty()
        full_response = ""

        with st.spinner("Thinking... 🤔"):
            response = llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                stop=["User:", "System:"],
                stream=True
            )

            for chunk in response:
                token = chunk["choices"][0]["text"]
                full_response += token
                placeholder.markdown(full_response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response.strip()
    })