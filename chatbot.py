from llama_cpp import Llama

# ✅ Load model (USE FULL PATH)
llm = Llama(
    model_path=r"D:\llama.cpp\models\gemma-4-E4B-it-Q4_K_M.gguf",
    n_ctx=2048,        # context window
    n_threads=8        # adjust based on CPU
)

print("🧠 Local Gemma Chatbot (type 'exit' to quit)\n")

# ✅ System prompt (AI personality)
SYSTEM_PROMPT = """You are a helpful, intelligent, and concise AI assistant of Shyam Thakur.
Always give clear, structured, and accurate answers.
Avoid unnecessary repetition.
"""

# ✅ Store conversation history(list format)
chat_history = []

# ✅ Max memory limit (sliding window)
MAX_HISTORY = 6   # last 6 exchanges

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

     # Add user message
    chat_history.append({"role": "user", "content": user_input})

    # 🔥 Trim memory (important)
    chat_history = chat_history[-MAX_HISTORY:]

     # ✅ Build structured prompt
    prompt = f"System: {SYSTEM_PROMPT}\n"

    for msg in chat_history:
        if msg["role"] == "user":
            prompt += f"User: {msg['content']}\n"
        else:
            prompt += f"Assistant: {msg['content']}\n"

    prompt += "Assistant:"


    # ✅ Generate response
    response = llm(
        prompt,
        max_tokens=200,
        temperature=0.7,
        top_p=0.9,
        stop=["User:", "System:"]
    )

    bot_reply = response["choices"][0]["text"].strip()

    print("Bot:", bot_reply)

      # Add assistant response to memory
    chat_history.append({"role": "assistant", "content": bot_reply})