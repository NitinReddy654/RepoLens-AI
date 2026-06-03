"""Unit tests for static repository analysis (offline)."""

from api.repo_analysis import build_session_analysis, get_change_impact
from api.query_router import QueryIntent, classify_intent


def test_build_session_analysis_dependency_graph():
    files = {
        "main.py": "from auth import verify\n# TODO: add rate limit",
        "auth.py": "from db import connect",
        "db.py": "def connect(): pass",
    }
    analysis = build_session_analysis(files)
    assert analysis["file_count"] == 3
    assert analysis["todo_count"] >= 1
    deps = analysis.get("dependency_graph", {}).get("main.py", [])
    assert "auth.py" in deps


def test_coupling_and_risk_detection():
    large_content = "\n".join([f"line {i}" for i in range(500)])
    files = {"big.py": large_content + "\nAPI_KEY = 'bad'"}
    analysis = build_session_analysis(files)
    assert any(r["risk_type"] == "large_file" for r in analysis["risk_signals"])
    assert analysis["largest_files"][0]["filename"] == "big.py"


def test_change_impact():
    files = {
        "a.py": "from b import x",
        "b.py": "from c import y",
        "c.py": "val = 1",
    }
    analysis = build_session_analysis(files)
    impact = get_change_impact(analysis, "c.py")
    assert "c.py" in impact["target_file"] or impact["target_file"].endswith("c.py")


def test_query_intent_classification():
    assert classify_intent("Give me an architecture overview")[0] == QueryIntent.ARCHITECTURE
    assert classify_intent("What are the riskiest files?")[0] == QueryIntent.RISK
    intent, target = classify_intent("If I modify auth.py what breaks?")
    assert intent == QueryIntent.CHANGE_IMPACT
    assert target == "auth.py"
