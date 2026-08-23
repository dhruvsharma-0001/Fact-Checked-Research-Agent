# 🔬 Fact-Checked Research Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.0%2B-FF6B6B?logo=chainlink&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An autonomous research agent built with **LangGraph** that plans sub-questions, executes parallel web searches, **cross-checks its own findings with an automated critique loop**, and re-investigates weak claims before synthesizing an executive report.


Most research agents stop at *Plan ➔ Search ➔ Summarize*. This agent adds the verification loop that surfaces contradictions, checks source confidence, and prevents ungrounded hallucinations.

---

## 🏗️ Architecture

```
        ┌──────────┐      ┌──────────────┐      ┌─────────────┐      ┌───────────┐
 START ─▶│   Plan   │─────▶│   Research   │─────▶│   Critique  │─────▶│   Write   │──▶ END
        └──────────┘      └──────────────┘      └─────────────┘      └───────────┘
                                 ▲                     │
                                 └────── Flagged? ─────┘
                                    (Re-research only
                                     the flagged ones)
```

1. **`plan`**: Breaks the broad research question into 3–5 independent, targeted sub-questions.
2. **`research`**: Concurrently searches the web (DuckDuckGo / Tavily) and extracts key factual claims, source URLs, and confidence ratings per sub-topic.
3. **`critique`**: Fact-checking critic reviews all findings for contradictions and weak citations. Questionable findings are flagged by `sub_question_id`.
4. **Conditional Edge (`_should_continue`)**: If flags exist and the revision budget (`max_revisions`, default 2) is not exceeded, loops back to `research` targeting **only the flagged sub-questions**.
5. **`write`**: Synthesizes verified findings into a cohesive Markdown executive report, explicitly calling out any unresolved flags with lower confidence.

---

## ✨ Features

- 🔄 **Self-Correcting Verification Loop**: Capped revision cycles prevent infinite loops while ensuring claim accuracy.
- ⚡ **Multi-Provider Support**: Supports **Groq Cloud** (ultra-fast open-weight models), **Google Gemini**, **OpenAI / DeepSeek**, **Anthropic Claude**, and **Deterministic Mock Mode** (100% free offline testing).
- 🦆 **100% Free Web Search**: Native **DuckDuckGo** live web search out-of-the-box (zero API keys required), with optional **Tavily** support.
- 💻 **Interactive Streamlit Web UI**: Real-time graph execution tracker, interactive claims inspector, critique audit history, and one-click report downloads.
- 📊 **Enhanced CLI with Live Streaming**: Step-by-step terminal execution with `--mock`, `--provider`, `--search`, and `--output` options.
- 🛡️ **Secure Credential Handling**: All API keys are loaded securely in the background via `.env` without exposing keys on the UI.

---

## 📁 Repository Structure

```
├── app.py              # Streamlit interactive web dashboard
├── graph.py            # LangGraph StateGraph pipeline & conditional edges
├── nodes.py            # Graph node implementations (plan, research, critique, write)
├── state.py            # Shared TypedDict state schema (ResearchState)
├── llm.py              # Multi-provider LLM client (Groq, Gemini, OpenAI, Claude, Mock)
├── search.py           # Web search clients (DuckDuckGo, Tavily, Mock)
├── utils.py            # Defensive JSON parsing and prompt formatters
├── main.py             # CLI entrypoint with streaming execution
├── test_llm.py         # Unit & graph integration test suite
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Git exclusion rules (prevents credential leaks)
└── LICENSE             # MIT License
```

---

## 🚀 Quickstart

### 1. Clone & Setup Virtual Environment

```bash
git clone https://github.com/your-username/fact-checked-research-agent.git
cd fact-checked-research-agent

python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Keys

```bash
cp .env.example .env
```

Edit `.env` with your preferred API keys:
```ini
# Choose LLM Provider: 'groq', 'gemini', 'openai', 'anthropic', or 'mock'
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here

# Search Provider: 'duckduckgo' (Free, no key needed) or 'tavily'
SEARCH_PROVIDER=duckduckgo
```

> **Tip:** You can run the entire agent **100% free** using Groq (`GROQ_API_KEY`) + DuckDuckGo search (`SEARCH_PROVIDER=duckduckgo`).

---

## 🖥️ Usage

### Launch Interactive Web Dashboard
```bash
streamlit run app.py
# or
python main.py --web
```
Open `http://localhost:8501` in your browser.

### Terminal CLI Execution
```bash
# Live research with default provider and live web search
python main.py "Should companies let AI agents deploy code without review?"

# Run with Groq & DuckDuckGo search
python main.py "Is Rust replacing C++ in high-frequency trading?" --provider groq --search duckduckgo

# Offline / Mock Mode (Free & instant deterministic test)
python main.py "Are quantum computers close to breaking RSA-2048?" --mock -o report.md
```

---

## 🧪 Testing

Run the unit and end-to-end integration test suite:

```bash
python -m unittest test_llm.py
```

---

## 💡 Key Design Decisions & Interview Notes

- **Flags reference `sub_question_id`, not claim text**: Matching claims by exact text breaks when models rephrase claims across revisions. Referencing by `id` guarantees stable lookups.
- **Explicit Revision Budget (`max_revisions`)**: Uncapped agentic feedback loops can run infinitely on contentious queries. Capping the budget ensures deterministic termination.
- **Defensive JSON Extraction**: Real LLMs occasionally prepend commentary or markdown formatting. The custom parser cleans fenced code blocks and falls back gracefully.
- **Parallel Fan-out with Controlled Concurrency**: Sub-questions are researched concurrently using thread workers, drastically cutting execution latency while respecting rate limits.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
