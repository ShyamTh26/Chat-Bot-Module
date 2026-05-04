import streamlit as st
from llama_cpp import Llama
import time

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
# 🎨 PAGE CONFIG
# ==============================

st.set_page_config(
    page_title="Local AI Chatbot",
    page_icon="🧠",
    layout="wide"
)

# ==============================
# 🎛️ SIDEBAR (ChatGPT-style controls)
# ==============================

with st.sidebar:
    st.title("⚙️ Settings")

    temperature = st.slider("Temperature", 0.1, 1.0, 0.7)
    max_tokens = st.slider("Max Tokens", 50, 5000, 200)

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ==============================
# 🧠 SYSTEM PROMPT
# ==============================

SYSTEM_PROMPT = """You are a helpful, intelligent, and concise AI assistant.
Give structured and clear answers.
"""

MAX_HISTORY = 6

# ==============================
# 💬 SESSION STATE
# ==============================

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==============================
# 🧠 HEADER
# ==============================

st.title("🧠 Local Gemma Chatbot")
st.caption("Runs fully offline using llama.cpp")

# ==============================
# 💬 DISPLAY CHAT
# ==============================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ==============================
# 🧾 INPUT
# ==============================

user_input = st.chat_input("Type your message...")

if user_input:

    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ==============================
    # 🧠 BUILD PROMPT
    # ==============================

    history = st.session_state.messages[-MAX_HISTORY:]

    prompt = f"System: {SYSTEM_PROMPT}\n"

    for msg in history:
        if msg["role"] == "user":
            prompt += f"User: {msg['content']}\n"
        else:
            prompt += f"Assistant: {msg['content']}\n"

    prompt += "Assistant:"

    # ==============================
    # 🤖 RESPONSE (STREAMING EFFECT)
    # ==============================

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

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
            time.sleep(0.01)  # typing effect

    # Save response
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response.strip()
    })