# 💬 Streamlit AI Chatbot — LangChain Streaming + Memory

![Launch](assets/imgs/launch.png)

Production-ready Streamlit chatbot with **true token streaming**, **conversation memory**, and **provider-agnostic models** via `init_chat_model`. Ideal for demos, tutorials, and quick experiments.

---

## ✨ Features

- **Streaming responses** to the UI with `st.write_stream`.
- **Conversation memory** scoped to the Streamlit session.
- **Provider-agnostic**: use any model supported by `init_chat_model` (e.g., OpenAI).
- **Configurable**: system prompt, model name, temperature, max tokens in the sidebar.
- **Export chat transcript** as JSON.
- Clean error handling and state management.

---

## 🗂️ Project Structure

```

st-ai-chat/
├── app.py
├── assets/
│   └── imgs/
│       ├── api_key_added.png
│       ├── chat_in_progress.png
│       ├── code_rendering_in_chat.png
│       └── launch.png
├── readme.md
└── requirements.txt

````

---

## 🚀 Quickstart

### 1) Environment

- Python **3.10+**

```bash
python -m venv .venv && source .venv/bin/activate   # or use your preferred method
pip install -r requirements.txt
````

### 2) Configure API keys

This app uses `init_chat_model` from LangChain. The provider is inferred from the **model name**, and the corresponding API key must be present as an environment variable or in Streamlit secrets.

**OpenAI example** (for models like `gpt-4o-mini`):

* **Option A — environment variable**

  ```bash
  export OPENAI_API_KEY="sk-..."
  ```

* **Option B — Streamlit secrets** (`.streamlit/secrets.toml`)

  ```toml
  OPENAI_API_KEY = "sk-..."
  ```

> For other providers, set their respective env vars as required by LangChain’s `init_chat_model`.

### 3) Run

```bash
streamlit run app.py
```

---

## 🧭 Using the App

1. Select or edit the **model name**, **temperature**, and **max tokens** in the sidebar.
2. Optionally edit the **system prompt** to steer behavior.
3. Type messages into the chat input; responses stream live.

**Screenshots**

* API key configured via secrets / env:
  ![API key info](assets/imgs/api_key_added.png)

* Chat in progress with streaming:
  ![Chat streaming](assets/imgs/chat_in_progress.png)

* Code blocks render nicely in the chat:
  ![Code rendering](assets/imgs/code_rendering_in_chat.png)

---

## ⚙️ Configuration Cheatsheet

* **System Prompt**: Controls assistant behavior globally (sidebar).
* **Model Name**: e.g., `gpt-4o-mini` (OpenAI). Any model supported by `init_chat_model`.
* **Temperature**: Higher = more creative; lower = more deterministic.
* **Max Tokens**: Upper bound for generated output.

---

## 🧩 How It Works

* **Model factory** (`build_model`)
  Cached via `@st.cache_resource`; creates a streaming chat model:

  * `init_chat_model(model=..., temperature=..., max_tokens=..., streaming=True)`

* **Prompt + Chain** (`build_chain`)
  LCEL pipeline: `PromptTemplate(system + history + human) → Model → StrOutputParser()`.

* **Memory**
  Maintained in `st.session_state.history` as LangChain `HumanMessage` / `AIMessage`.

* **Streaming**
  `chain.stream({...})` yields chunks; Streamlit renders with `st.write_stream`.

* **Export**
  Sidebar button exports the full conversation as a `.json` transcript.

---

## 🔧 Customization

* **Default values** (in `app.py`):

  * `DEFAULT_MODEL = "gpt-4o-mini"`
  * `DEFAULT_TEMPERATURE = 0.2`
  * `DEFAULT_MAX_TOKENS = 512`
  * `DEFAULT_SYSTEM_PROMPT = "You are a concise, helpful assistant..."`

* **Change the look & feel**
  Add a `st.set_page_config(...)` icon/title or use a custom theme in `.streamlit/config.toml`.

* **Add guardrails / policies**
  Insert checks before sending the user input to the model.

* **Persist memory**
  Replace `st.session_state` with a database or file store to keep history across sessions.

* **Add tools / RAG**
  Introduce tools and retrieval chains, then extend the prompt with tool outputs or retrieved context.

---

## 🧪 Local Testing Tips

* Validate secrets are available:

  * Open the app with `streamlit run app.py` and check the sidebar info banner.
* If generation errors surface, confirm:

  * Correct **model name**
  * Matching **provider API key** in env or secrets
  * Reasonable **max tokens** and **temperature**

---

## 🛡️ Security Notes

* Keep API keys in environment variables or Streamlit secrets—never hardcode keys.
* Avoid logging raw user data or secrets in production.
* Review model/provider terms and rate limits.

---

## ❓ FAQ

**Q: Streaming doesn’t show tokens progressively.**
Ensure `streaming=True` in `init_chat_model` and the app runs with `st.write_stream` (already configured in `app.py`).

**Q: Which environment variable is required for my model?**
Depends on the provider. For OpenAI models (`gpt-*`), use `OPENAI_API_KEY`. For others, set the provider-specific key expected by LangChain.

**Q: Can I reset the conversation?**
Use **“Clear chat”** in the sidebar.

---

## 📦 Requirements

```
streamlit                 ==1.49.1
langchain                 ==0.3.27
langchain-core            ==0.3.75
langchain-openai          ==0.3.32
```

> Add provider-specific LangChain packages as needed (e.g., `langchain-anthropic`) when switching models.

---

## 🤝 Contributing

* Fork the repo, create a branch, make changes, and open a PR.
* Keep code **documented**, **typed**, and **lint-clean**.
* Prefer small, focused changes with clear commit messages.

---

## 📝 License

MIT. See `LICENSE`.

---

## 📬 Contact

For feedback and ideas, open an issue or PR in this repository.

