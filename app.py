"""Streamlit Web UI for the Fact-Checked Research Agent.

Run with:
    streamlit run app.py
"""

import os
import time
import json
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from graph import build_graph
from llm import get_llm_client, reset_llm_client, get_available_groq_models
from search import get_search_client, reset_search_client
from state import ResearchState


st.set_page_config(
    page_title="Fact-Checked Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown("""
<style>
    .metric-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 10px;
    }
    .badge-blue { background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
    .badge-green { background: rgba(34, 197, 94, 0.2); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3); }
    .badge-yellow { background: rgba(234, 179, 8, 0.2); color: #facc15; border: 1px solid rgba(234, 179, 8, 0.3); }
    .badge-purple { background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.3); }
    .badge-teal { background: rgba(20, 184, 166, 0.2); color: #2dd4bf; border: 1px solid rgba(20, 184, 166, 0.3); }
    
    .claim-box {
        background: rgba(255, 255, 255, 0.03);
        border-left: 4px solid #3b82f6;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 14px;
    }
    .flag-box {
        background: rgba(239, 68, 68, 0.08);
        border-left: 4px solid #ef4444;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 14px;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar Configuration (No API keys exposed on the UI; loaded securely via .env)
with st.sidebar:
    st.header("⚙️ Agent Settings")
    
    env_groq = os.getenv("GROQ_API_KEY")
    env_gemini = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    env_anthropic = os.getenv("ANTHROPIC_API_KEY")
    env_openai = os.getenv("OPENAI_API_KEY")
    env_tavily = os.getenv("TAVILY_API_KEY")
    
    # Provider Selection with Groq as #1 Top Priority
    provider_options = ["groq", "gemini", "openai", "anthropic", "mock"]
    
    if env_groq:
        default_idx = 0
    elif env_gemini:
        default_idx = 1
    elif env_openai:
        default_idx = 2
    elif env_anthropic:
        default_idx = 3
    else:
        default_idx = 0
        
    provider = st.selectbox(
        "LLM Provider",
        options=provider_options,
        index=default_idx,
        format_func=lambda x: {
            "groq": "⚡ Groq (1st Priority / Ultra Fast)",
            "gemini": "💎 Google Gemini",
            "openai": "🧠 OpenAI / DeepSeek",
            "anthropic": " Claude (Anthropic)",
            "mock": "🧪 Mock Mode (Deterministic / Free)"
        }[x]
    )
    
    # Model Selection
    if provider == "groq":
        groq_models = get_available_groq_models(env_groq)
        model = st.selectbox(
            "Groq Model",
            options=groq_models,
            index=0,
            help="Active models fetched from Groq Cloud"
        )
    elif provider == "gemini":
        model = st.selectbox(
            "Gemini Model",
            options=["gemini-3.6-flash", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-flash-latest"],
            index=0
        )
    elif provider == "openai":
        model = st.selectbox(
            "Model Name",
            options=["gpt-4o-mini", "gpt-4o", "deepseek-chat"],
            index=0
        )
    elif provider == "anthropic":
        model = st.selectbox(
            "Claude Model",
            options=["claude-sonnet-5", "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"],
            index=0
        )
    else:
        model = "mock-model"
        st.info("💡 Mock mode exercises the graph without API requests.")
        
    st.divider()
    
    # Search Engine Selection
    st.subheader("🔎 Search Engine")
    search_options = ["duckduckgo", "tavily", "mock"]
    search_provider = st.selectbox(
        "Search Provider",
        options=search_options,
        index=0,
        format_func=lambda x: {
            "duckduckgo": "🦆 DuckDuckGo (Live Search / Free)",
            "tavily": "🌐 Tavily Web Search",
            "mock": "🧪 Mock Search Engine"
        }[x]
    )

    st.divider()
    
    # Graph Controls
    max_revisions = st.slider("Max Fact-Check Revisions", min_value=1, max_value=5, value=2)
    
    st.divider()
    st.subheader("🔑 Environment Credentials")
    st.caption("All API keys are loaded securely from `.env` in the background.")
    col1, col2 = st.columns(2)
    with col1:
        st.caption(f"Groq: {'🟢 Active' if env_groq else '⚪ Not Set'}")
        st.caption(f"Gemini: {'🟢 Active' if env_gemini else '⚪ Not Set'}")
    with col2:
        st.caption(f"OpenAI: {'🟢 Active' if env_openai else '⚪ Not Set'}")
        st.caption(f"Tavily: {'🟢 Active' if env_tavily else '⚪ Not Set'}")



# Main Content Area
st.title("🔬 Fact-Checked Research Agent")
st.markdown(
    "A self-correcting research agent with an automated **fact-checking critique loop**. "
    "It breaks questions into sub-topics, searches the web, checks its own findings for contradictions or weak citations, "
    "and re-researches flagged claims before synthesizing the final report."
)

# Example Questions
examples = [
    "Should companies let AI agents deploy code without review?",
    "Are quantum computers close to breaking RSA-2048 encryption?",
    "Is Rust realistically replacing C++ in high-frequency trading?",
    "What are the latest commercial breakthroughs in solid-state batteries?"
]

selected_example = st.pills("Quick Examples", examples, label_visibility="collapsed")

# User Query Input
default_q = selected_example or "Should companies let AI agents deploy code without review?"
question = st.text_area("Research Question", value=default_q, height=85)

run_button = st.button("🚀 Start Fact-Checked Research", type="primary", use_container_width=True)


if run_button and question.strip():
    reset_llm_client()
    reset_search_client()
    
    try:
        get_llm_client(provider=provider, model=model, reset=True)
        get_search_client(provider=search_provider, reset=True)
    except Exception as e:
        st.error(f"❌ Initialization error: {e}")
        st.stop()
    
    initial_state: ResearchState = {
        "original_question": question.strip(),
        "sub_questions": [],
        "findings": [],
        "critic_flags": [],
        "revision_count": 0,
        "max_revisions": max_revisions,
        "final_report": None,
    }
    
    app = build_graph()
    
    # Progress visualization container
    status_container = st.status("Initializing research pipeline...", expanded=True)
    
    start_time = time.time()
    current_state = dict(initial_state)
    audit_history = []
    
    try:
        # Stream graph execution node by node
        for event in app.stream(initial_state):
            for node_name, node_output in event.items():
                current_state.update(node_output)
                
                if node_name == "plan":
                    sqs = node_output.get("sub_questions", [])
                    status_container.write(f"📋 **[Plan]** Generated {len(sqs)} targeted sub-questions:")
                    for sq in sqs:
                        status_container.write(f"&nbsp;&nbsp;&nbsp;&nbsp;• `[{sq['id']}]` {sq['question']}")
                        
                elif node_name == "research":
                    findings = node_output.get("findings", [])
                    rev = current_state.get("revision_count", 0)
                    pass_label = "Initial Pass" if rev == 0 else f"Revision Pass {rev}"
                    status_container.write(f"🔎 **[Research - {pass_label}]** Extracted {len(findings)} factual claims with citations.")
                    
                elif node_name == "critique":
                    flags = node_output.get("critic_flags", [])
                    rev = node_output.get("revision_count", 0)
                    audit_history.append({"revision": rev, "flags": flags})
                    
                    if flags:
                        status_container.write(f"⚖️ **[Critique - Pass {rev}]** Flagged **{len(flags)}** claim(s) for verification:")
                        for f in flags:
                            status_container.write(f"&nbsp;&nbsp;&nbsp;&nbsp;⚠️ `[{f['sub_question_id']}]`: {f['reason']}")
                    else:
                        status_container.write(f"✅ **[Critique - Pass {rev}]** All findings verified solid! Proceeding to synthesis.")
                        
                elif node_name == "write":
                    status_container.write("📝 **[Write]** Synthesizing verified findings into executive report...")
        
        elapsed_time = round(time.time() - start_time, 2)
        status_container.update(label=f" Research complete in {elapsed_time}s!", state="complete", expanded=False)
        
    except Exception as e:
        status_container.update(label="❌ Execution encountered an issue", state="error", expanded=True)
        err_msg = str(e)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "rate" in err_msg.lower():
            st.error(
                f"⚠️ **Rate Limit Reached:** Google Gemini encountered a temporary quota limit.\n\n"
                f"Please wait a few moments and try again, or switch Search Engine to **DuckDuckGo** in the sidebar."
            )
        else:
            st.error(f"❌ Error during research execution: {e}")
        st.stop()
    
    # Results Section
    st.divider()
    
    # Overview Metrics Badges
    revisions_used = current_state.get("revision_count", 0)
    total_claims = len(current_state.get("findings", []))
    active_flags = len(current_state.get("critic_flags", []))
    
    st.markdown(f"""
    <div>
        <span class="metric-badge badge-blue">⏱️ Runtime: {elapsed_time}s</span>
        <span class="metric-badge badge-teal">🤖 Model: {model}</span>
        <span class="metric-badge badge-green">📚 Claims Analyzed: {total_claims}</span>
        <span class="metric-badge badge-purple">🔄 Revisions: {revisions_used} / {max_revisions}</span>
        <span class="metric-badge {'badge-yellow' if active_flags > 0 else 'badge-green'}">
            {'⚠️ Unresolved Flags: ' + str(active_flags) if active_flags > 0 else ' Verified Fact-Checked'}
        </span>
    </div>
    """, unsafe_allow_html=True)
    
    tab_report, tab_findings, tab_critique, tab_state = st.tabs([
        "📑 Executive Report",
        "🔍 Sub-Questions & Claims",
        "⚖️ Fact-Check Audit",
        "📊 Raw State"
    ])
    
    with tab_report:
        report_content = current_state.get("final_report", "No report generated.")
        
        if active_flags > 0:
            st.warning(
                f"**Note:** {active_flags} finding(s) could not be fully cross-verified within the revision budget. "
                "They are highlighted with lower confidence in the report."
            )
            
        st.markdown(report_content)
        
        st.download_button(
            label="📥 Download Report (.md)",
            data=report_content,
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown"
        )
        
    with tab_findings:
        st.subheader("Extracted Factual Claims")
        sq_map = {sq["id"]: sq["question"] for sq in current_state.get("sub_questions", [])}
        
        for f in current_state.get("findings", []):
            sq_id = f.get("sub_question_id", "sq_?")
            question_text = sq_map.get(sq_id, "Sub-question")
            conf = f.get("confidence", 0.0)
            
            st.markdown(f"""
            <div class="claim-box">
                <strong>[{sq_id}] {question_text}</strong><br/>
                <p style="margin-top: 6px; margin-bottom: 6px;">💡 <em>{f.get('claim', '')}</em></p>
                <small style="color: #94a3b8;">🔗 Source: <code>{f.get('source', 'Unknown')}</code> | Confidence: <strong>{conf}</strong></small>
            </div>
            """, unsafe_allow_html=True)
            
    with tab_critique:
        st.subheader("Fact-Check Critique History")
        if not audit_history:
            st.info("No critique passes logged.")
        else:
            for audit in audit_history:
                st.markdown(f"#### Pass {audit['revision']}")
                flags = audit.get("flags", [])
                if not flags:
                    st.success("No contradictions or weak sources found in this pass.")
                else:
                    for fl in flags:
                        st.markdown(f"""
                        <div class="flag-box">
                            <strong>Sub-Question: <code>{fl.get('sub_question_id')}</code></strong><br/>
                            <span>⚠️ {fl.get('reason')}</span>
                        </div>
                        """, unsafe_allow_html=True)
                        
    with tab_state:
        st.subheader("LangGraph Final State")
        st.json(current_state)
