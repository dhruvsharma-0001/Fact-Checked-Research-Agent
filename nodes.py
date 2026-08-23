"""The four nodes of the graph: plan -> research -> critique -> write,
with critique able to loop back to research when it flags something.
"""

from llm import get_llm_client
from search import get_search_client
from state import ResearchState
from utils import format_findings, format_flags, format_results, parse_json_list, parse_json_object


def plan(state: ResearchState) -> dict:
    llm = get_llm_client()
    prompt = (
        "Break the following question into 3-5 specific, independently-"
        "researchable sub-questions. Return ONLY a JSON list of strings.\n\n"
        f"Question: {state['original_question']}"
    )
    questions = parse_json_list(llm.complete(prompt))
    sub_questions = [{"id": f"sq_{i}", "question": q} for i, q in enumerate(questions)]
    return {"sub_questions": sub_questions}


def _research_targets(state: ResearchState) -> list:
    """All sub-questions on the first pass; only the ones a critic flag
    points at (by id) on any revision pass. Matching by id instead of by
    claim text means a real LLM slightly rephrasing a claim can't break
    the lookup."""
    if state.get("revision_count", 0) == 0:
        return state["sub_questions"]

    flagged_ids = {flag["sub_question_id"] for flag in state.get("critic_flags", [])}
    return [sq for sq in state["sub_questions"] if sq["id"] in flagged_ids]


from concurrent.futures import ThreadPoolExecutor


def _research_single(sq: dict, searcher, llm) -> dict:
    results = searcher.search(sq["question"])
    prompt = (
        f"Given these search results, extract the key factual claim that "
        f"answers: {sq['question']}\n\nSearch results:\n{format_results(results)}\n\n"
        'Return ONLY a JSON object: {"claim": "...", "source": "...", "confidence": 0.0-1.0}'
    )
    finding = parse_json_object(llm.complete(prompt))
    if not isinstance(finding, dict):
        finding = {}
    finding.setdefault("claim", f"Information regarding {sq['question']}")
    finding.setdefault("source", "Web Search" if results else "Unknown")
    finding.setdefault("confidence", 0.7 if results else 0.4)
    finding["sub_question_id"] = sq["id"]
    return finding


def research(state: ResearchState) -> dict:
    llm = get_llm_client()
    searcher = get_search_client()
    targets = _research_targets(state)

    if not targets:
        return {"findings": state.get("findings", [])}

    # Research sub-questions with controlled concurrency to prevent API rate-limits
    with ThreadPoolExecutor(max_workers=min(2, len(targets))) as executor:
        futures = [executor.submit(_research_single, sq, searcher, llm) for sq in targets]
        new_findings = [f.result() for f in futures]


    existing = state.get("findings", [])
    new_ids = {f["sub_question_id"] for f in new_findings}
    merged = [f for f in existing if f["sub_question_id"] not in new_ids] + new_findings
    return {"findings": merged}



def critique(state: ResearchState) -> dict:
    llm = get_llm_client()
    prompt = (
        "You are a fact-checking critic. Review these findings for "
        "contradictions between claims, or claims resting on only one weak "
        "source. Flag anything questionable by its [sub_question_id].\n\n"
        f"Findings:\n{format_findings(state['findings'])}\n\n"
        'Return ONLY a JSON list of flags: [{"sub_question_id": "sq_0", '
        '"reason": "..."}]. Return [] if everything looks solid.'
    )
    flags = parse_json_list(llm.complete(prompt))
    return {
        "critic_flags": flags,
        "revision_count": state.get("revision_count", 0) + 1,
    }


def write(state: ResearchState) -> dict:
    llm = get_llm_client()
    prompt = (
        f"Write a clear report answering: {state['original_question']}\n\n"
        f"Findings:\n{format_findings(state['findings'])}\n\n"
        f"Still-unresolved flags (mention with lower confidence, don't just "
        f"drop them):\n{format_flags(state['critic_flags'])}"
    )
    return {"final_report": llm.complete(prompt)}
