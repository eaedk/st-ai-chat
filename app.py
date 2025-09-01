"""
Streamlit Chatbot (Streaming + Memory) — LangChain + init_chat_model

Features
- True token streaming to the UI
- Conversation memory (per-session) with download/export
- System prompt control, temperature, and model name selector
- Robust state handling and clean error surfaces
- Works with any provider supported by `init_chat_model` (e.g., OpenAI) via env vars

Quickstart
1) Install requirements (see requirements.txt below)
2) Set your API key(s), e.g.:
   - export OPENAI_API_KEY="sk-..."
   or use .streamlit/secrets.toml (see sample below)
3) Run: streamlit run app.py
"""

from __future__ import annotations
import os
import json
from typing import List, Generator

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser


# -----------------------------
# Configuration & Utilities
# -----------------------------
APP_TITLE = "Streamlit Chatbot — LangChain Streaming + Memory"
DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, helpful assistant. Keep answers direct and practical."
)
DEFAULT_MODEL = "gpt-4o-mini"  # Change freely; any supported model name works
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 512  # Adjust per model/provider limits

def get_secret(key: str) -> str | None:
    """
    Fetch a secret from Streamlit secrets or environment variables.
    """
    # 1) .streamlit/secrets.toml
    if key in st.secrets:
        return st.secrets[key]
    # 2) Environment variable
    return os.getenv(key)


# -----------------------------
# Model Factory (cached)
# -----------------------------
@st.cache_resource(show_spinner=False)
def build_model(model_name: str, temperature: float, max_tokens: int):
    """
    Create and cache the LangChain chat model with streaming enabled.

    `init_chat_model` automatically selects the correct provider
    based on `model_name` and available environment variables.
    Example:
      - "gpt-4o-mini" -> requires OPENAI_API_KEY
      - Other providers may require other env vars (see their docs)
    """
    # Most providers accept `max_tokens` and `temperature`.
    # `streaming=True` is crucial for token streaming.
    model = init_chat_model(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=True,
    )
    return model


# -----------------------------
# Prompt / Chain Factory
# -----------------------------
def build_chain(model):
    """
    Build the LCEL chain: (Prompt -> Model -> String).
    History is injected at runtime via the input dict.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{system_prompt}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )
    return prompt | model | StrOutputParser()


# -----------------------------
# Streaming helper
# -----------------------------
def stream_response(chain, *, system_prompt: str, history: List[BaseMessage], user_input: str) -> Generator[str, None, None]:
    """
    Stream token chunks from the chain to Streamlit.
    """
    # Each chunk here is a string piece thanks to StrOutputParser()
    for chunk in chain.stream({"system_prompt": system_prompt, "history": history, "input": user_input}):
        yield chunk


# -----------------------------
# Session State (Memory)
# -----------------------------
def init_session_state():
    """
    Initialize Streamlit session state for chat history and UI controls.
    """
    if "history" not in st.session_state:
        st.session_state.history: List[BaseMessage] = []  # LangChain messages
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
    if "model_name" not in st.session_state:
        st.session_state.model_name = DEFAULT_MODEL
    if "temperature" not in st.session_state:
        st.session_state.temperature = DEFAULT_TEMPERATURE
    if "max_tokens" not in st.session_state:
        st.session_state.max_tokens = DEFAULT_MAX_TOKENS


def add_user_message(content: str):
    st.session_state.history.append(HumanMessage(content=content))


def add_ai_message(content: str):
    st.session_state.history.append(AIMessage(content=content))


def clear_history():
    st.session_state.history = []


# -----------------------------
# Page Layout
# -----------------------------
def sidebar():
    with st.sidebar:
        st.header("⚙️ Settings")

        st.text("Provider Keys")
        st.caption(
            "For OpenAI models, set `OPENAI_API_KEY` via env vars or Streamlit secrets. "
            "Other providers may require their own keys (handled by `init_chat_model`)."
        )

        st.session_state.system_prompt = st.text_area(
            "System Prompt",
            value=st.session_state.system_prompt,
            height=120,
            help="Controls the assistant's behavior.",
        )

        st.session_state.model_name = st.text_input(
            "Model Name",
            value=st.session_state.model_name,
            help="E.g., gpt-4o-mini (OpenAI) or any `init_chat_model`-supported name.",
        )

        st.session_state.temperature = st.slider(
            "Temperature", min_value=0.0, max_value=1.0, value=float(st.session_state.temperature), step=0.05
        )

        st.session_state.max_tokens = st.number_input(
            "Max Tokens",
            min_value=64,
            max_value=8192,
            value=int(st.session_state.max_tokens),
            step=64,
            help="Generation cap per response.",
        )

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧹 Clear chat", use_container_width=True):
                clear_history()
                st.rerun()
        with col2:
            # Export conversation as JSON for auditing or training
            transcript = [
                {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
                for m in st.session_state.history
            ]
            st.download_button(
                "⬇️ Export chat (.json)",
                data=json.dumps(transcript, ensure_ascii=False, indent=2),
                file_name="chat_transcript.json",
                mime="application/json",
                use_container_width=True,
            )

        st.caption("Tip: Keep the system prompt crisp. Use a low temperature for consistent outputs.")


def render_history():
    """
    Display the full conversation history in chat bubbles.
    """
    for msg in st.session_state.history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(msg.content)


# -----------------------------
# Main App
# -----------------------------
def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="💬", layout="centered")
    init_session_state()
    sidebar()

    st.title("💬 Streamlit Chatbot")
    st.caption("LangChain • Streaming • Memory • `init_chat_model`")

    # Guardrail: if no key for the chosen provider, many SDKs will raise.
    # Surface a clear message here so users can fix configuration quickly.
    # For OpenAI, we check OPENAI_API_KEY specifically.
    if st.session_state.model_name.startswith("gpt-"):
        if not get_secret("OPENAI_API_KEY"):
            st.info(
                "Set `OPENAI_API_KEY` in environment or `.streamlit/secrets.toml` "
                "to use OpenAI models (e.g., gpt-4o-mini).",
                icon="🔑",
            )

    render_history()

    user_input = st.chat_input("Type your message and press Enter…")
    if user_input:
        # 1) Persist user message
        add_user_message(user_input)
        with st.chat_message("user"):
            st.markdown(user_input)

        # 2) Build / fetch the chain
        try:
            model = build_model(
                model_name=st.session_state.model_name,
                temperature=float(st.session_state.temperature),
                max_tokens=int(st.session_state.max_tokens),
            )
            chain = build_chain(model)

            # 3) Stream response
            with st.chat_message("assistant"):
                chunks = stream_response(
                    chain,
                    system_prompt=st.session_state.system_prompt,
                    history=st.session_state.history[:-1],  # exclude the just-added user msg from duplication
                    user_input=user_input,
                )
                full_text = st.write_stream(chunks)

            # 4) Save assistant message to memory
            add_ai_message(full_text)

        except Exception as e:
            # Keep it short and actionable.
            st.error(f"Generation failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
