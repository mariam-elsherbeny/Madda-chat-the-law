import os
import streamlit as st
from google import genai
from google.genai import errors, types
from search import Searcher

MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")

REWRITE = """حوّل آخر سؤال من المستخدم إلى استعلام بحث بالعربية الفصحى القانونية عن قانون العمل المصري، مع مراعاة سياق المحادثة. أخرج الاستعلام فقط."""

ANSWER = """أنت مساعد لقانون العمل المصري رقم 14 لسنة 2025.
- أجب فقط من المواد المرفقة، واذكر أرقام المواد.
- أجب بلغة المستخدم وبأسلوب بسيط.
- إذا لم تكن الإجابة في المواد فقل ذلك بوضوح ولا تخمّن.
- إذا كانت الإجابة تتوقف على تفصيلة ناقصة (مثل مدة الخدمة أو نوع العقد) فاسأل عنها.
- القانون لا يسري على العاملين بأجهزة الدولة ولا عمال الخدمة المنزلية."""


@st.cache_resource
def load():
    return Searcher(), genai.Client()


def ask(client, system, messages):
    contents = [{"role": "model" if m["role"] == "assistant" else "user",
                 "parts": [{"text": m["content"]}]} for m in messages]
    try:
        reply = client.models.generate_content(
            model=MODEL, contents=contents,
            config=types.GenerateContentConfig(system_instruction=system))
    except errors.APIError as e:
        if e.code == 429:
            st.warning("تم تجاوز حد الاستخدام المجاني. انتظر دقيقة ثم أعد المحاولة.")
            st.stop()
        raise
    return reply.text or ""


st.markdown("<style>.stMarkdown, textarea {direction: rtl; text-align: right;}</style>",
            unsafe_allow_html=True)
st.title("مساعد قانون العمل المصري")
st.caption("للمعلومات العامة فقط، وليس استشارة قانونية.")
searcher, client = load()
history = st.session_state.setdefault("history", [])

for m in history:
    st.chat_message(m["role"]).markdown(m["content"])

if question := st.chat_input("ماذا يحدث لو...؟"):
    st.chat_message("user").markdown(question)
    messages = history[-6:] + [{"role": "user", "content": question}]
    with st.spinner("جاري البحث..."):
        query = ask(client, REWRITE, messages)
        found = searcher.search(f"{question}\n{query}")
        context = "\n\n".join(f"[{a['article']}] {a['path']}\n{a['text']}" for a in found)
        prompt = f"المواد:\n{context}\n\nالسؤال: {question}"
        answer = ask(client, ANSWER, history[-6:] + [{"role": "user", "content": prompt}])
    st.chat_message("assistant").markdown(answer)
    with st.expander("المواد التي تم البحث فيها"):
        for a in found:
            st.markdown(f"**{a['article']}**\n\n{a['text']}")
    history += [{"role": "user", "content": question},
                {"role": "assistant", "content": answer}]
