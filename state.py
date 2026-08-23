"""Shared state schema for the research graph.

Every node reads from this schema and returns a partial state update.
LangGraph merges node returns back into the global ResearchState dictionary.
"""


from typing import TypedDict, List, Optional


class SubQuestion(TypedDict):
    id: str
    question: str


class Finding(TypedDict):
    sub_question_id: str
    claim: str
    source: str
    confidence: float


class CriticFlag(TypedDict):
    sub_question_id: str
    reason: str


class ResearchState(TypedDict):
    original_question: str
    sub_questions: List[SubQuestion]
    findings: List[Finding]
    critic_flags: List[CriticFlag]
    revision_count: int
    max_revisions: int
    final_report: Optional[str]
