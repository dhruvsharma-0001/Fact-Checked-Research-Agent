"""CLI entrypoint.

Usage:
    python main.py "your research question"
    python main.py --web
    python main.py "your research question" --provider mock --output report.md
"""

import argparse
import subprocess
import sys
import time

from dotenv import load_dotenv
load_dotenv()

from graph import build_graph
from llm import get_llm_client, reset_llm_client
from search import get_search_client, reset_search_client
from state import ResearchState


def run_cli(question: str, provider: str = None, model: str = None, search_provider: str = None, mock: bool = False, max_revisions: int = 2, output_file: str = None):
    if mock:
        provider = "mock"
        search_provider = "mock"

    reset_llm_client()
    reset_search_client()
    get_llm_client(provider=provider, model=model, reset=True)
    get_search_client(provider=search_provider, reset=True)

    app = build_graph()

    initial_state: ResearchState = {
        "original_question": question,
        "sub_questions": [],
        "findings": [],
        "critic_flags": [],
        "revision_count": 0,
        "max_revisions": max_revisions,
        "final_report": None,
    }

    print(f"\n🔬 Fact-Checked Research Agent")
    print(f"📌 Question: {question}")
    print(f"⚙️  Provider: {provider or 'auto'} | Search: {search_provider or 'auto'} | Max Revisions: {max_revisions}\n")
    print("-" * 60)

    start_time = time.time()
    current_state = dict(initial_state)

    for event in app.stream(initial_state):
        for node_name, node_output in event.items():
            current_state.update(node_output)

            if node_name == "plan":
                sqs = node_output.get("sub_questions", [])
                print(f"📋 [plan] Generated {len(sqs)} sub-questions:")
                for sq in sqs:
                    print(f"   • [{sq['id']}] {sq['question']}")
                print()

            elif node_name == "research":
                rev = current_state.get("revision_count", 0)
                pass_label = "Initial Pass" if rev == 0 else f"Revision Pass {rev}"
                print(f"🔎 [research] Completed {pass_label} ({len(node_output.get('findings', []))} total claims recorded).")

            elif node_name == "critique":
                flags = node_output.get("critic_flags", [])
                rev = node_output.get("revision_count", 0)
                if flags:
                    print(f"⚖️  [critique] Pass {rev}: Flagged {len(flags)} claim(s) for re-investigation:")
                    for fl in flags:
                        print(f"   ⚠️  [{fl['sub_question_id']}]: {fl['reason']}")
                else:
                    print(f"✅ [critique] Pass {rev}: All findings verified solid!")
                print()

            elif node_name == "write":
                print("📝 [write] Synthesizing final report...\n")

    elapsed = round(time.time() - start_time, 2)

    print("=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    report = current_state.get("final_report", "")
    print(report)
    print("\n" + "-" * 60)
    print(f"⏱️  Completed in {elapsed}s | Revisions used: {current_state.get('revision_count', 0)}")
    print("-" * 60)

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"💾 Report saved to: {output_file}\n")


def main():
    parser = argparse.ArgumentParser(description="Fact-Checked Research Agent")
    parser.add_argument("question", nargs="*", help="Research question to answer")
    parser.add_argument("--web", action="store_true", help="Launch the interactive Streamlit Web UI")
    parser.add_argument("--provider", choices=["groq", "gemini", "openai", "anthropic", "mock"], default=None, help="LLM Provider")
    parser.add_argument("--model", default=None, help="Specific model name (e.g. llama-3.3-70b-versatile, gemini-3.6-flash, gpt-4o-mini)")
    parser.add_argument("--search", choices=["duckduckgo", "tavily", "mock"], default=None, help="Search Engine Provider")
    parser.add_argument("--mock", action="store_true", help="Run with deterministic mock models & mock search")
    parser.add_argument("--max-revisions", type=int, default=2, help="Maximum number of critique revision loops")
    parser.add_argument("--output", "-o", default=None, help="Path to save the generated report (.md)")

    args = parser.parse_args()

    if args.web:
        print("🚀 Starting Streamlit Web UI...")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
        return

    if not args.question:
        parser.print_help()
        print('\nExample:\n  python main.py "Should companies let AI agents deploy code without review?"')
        print('  python main.py --web')
        sys.exit(1)

    question_text = " ".join(args.question)
    run_cli(
        question=question_text,
        provider=args.provider,
        model=args.model,
        search_provider=args.search,
        mock=args.mock,
        max_revisions=args.max_revisions,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()


