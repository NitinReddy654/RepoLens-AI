"""Query intent routing for specialized RAG behavior.

Classifies user questions into analysis modes so RepoLens can apply the right
prompt template and inject pre-computed repository intelligence (architecture
graph, risks, change-impact hints) before vector retrieval.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional, Tuple


class QueryIntent(str, Enum):
    GENERAL = "general"
    ARCHITECTURE = "architecture"
    RISK = "risk"
    CHANGE_IMPACT = "change_impact"


_ARCHITECTURE = re.compile(
    r"\b(architecture|system design|components?|modules?|overview|how does .+ interact|"
    r"service boundar|data flow|layer|structure of)\b",
    re.I,
)
_RISK = re.compile(
    r"\b(risk|risks|riskiest|coupling|coupled|debt|smell|bottleneck|security|vulnerab|"
    r"todo|fixme|technical debt|complex|largest file|dangerous)\b",
    re.I,
)
_IMPACT = re.compile(
    r"\b(if i modify|if i change|what breaks|affected|depend on|depends on|"
    r"impact of changing|what files.+(affect|break)|downstream)\b",
    re.I,
)
_FILE_REF = re.compile(
    r"([\w./-]+\.(?:py|js|ts|tsx|jsx|md|json|ya?ml|html|css))",
    re.I,
)


def classify_intent(question: str) -> Tuple[QueryIntent, Optional[str]]:
    """
    Return (intent, optional_target_file) for a natural-language question.
    """
    file_match = _FILE_REF.search(question)
    target_file = file_match.group(1) if file_match else None

    if _IMPACT.search(question) or (
        target_file and re.search(r"\b(modify|change|edit|update|refactor)\b", question, re.I)
    ):
        return QueryIntent.CHANGE_IMPACT, target_file

    if _ARCHITECTURE.search(question):
        return QueryIntent.ARCHITECTURE, target_file

    if _RISK.search(question):
        return QueryIntent.RISK, target_file

    return QueryIntent.GENERAL, target_file
