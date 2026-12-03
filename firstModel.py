import os
import streamlit as st
from openai import OpenAI
from streamlit.errors import StreamlitSecretNotFoundError

st.set_page_config(page_title="My NVIDIA NIM AI App")
st.title("My AI Chat App")


def get_nvidia_key():
    env_key = os.environ.get("NVIDIA_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets.get("NVIDIA_API_KEY")
    except StreamlitSecretNotFoundError:
        return None


api_key = get_nvidia_key()

if not api_key:
    st.error(
        'Set `$env:NVIDIA_API_KEY="nvapi-..."` in the same PowerShell window before running Streamlit.'
    )
    st.stop()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
)

system_job = st.text_input(
    "Give the AI its job:",
    value="You are Albert Einstein. Keep answers clear, friendly, and concise.",
)

model_name = st.selectbox(
    "Choose NIM model:",
    [
       
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "nvidia/nemotron-3-ultra-550b-a55b",
    ],
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Ask anything...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    api_messages = [{"role": "system", "content": system_job}] + st.session_state.messages

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            res = client.chat.completions.create(
                model=model_name,
                messages=api_messages,
            )
            reply = res.choices[0].message.content
            st.write(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})