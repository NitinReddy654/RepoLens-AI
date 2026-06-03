"""Unit tests for repository health score computation."""

from api.repo_analysis import build_session_analysis, compute_health_score


def test_health_score_perfect_repo():
    files = {"utils.py": "def add(a, b):\n    return a + b\n"}
    analysis = build_session_analysis(files)
    result = compute_health_score(analysis)
    assert result["health_score"] >= 85
    assert "score_breakdown" in result
    assert "weights" in result["score_breakdown"]


def test_health_score_penalizes_todos_and_large_files():
    files = {
        "big.py": "\n".join([f"x = {i}  # TODO: fix" for i in range(450)]),
        "auth.py": "API_KEY = 'secret'\npassword = 'x'",
    }
    analysis = build_session_analysis(files)
    result = compute_health_score(analysis)
    assert result["health_score"] < 80
    assert result["total_todos"] > 0
    assert len(result["top_risks"]) >= 1
    assert len(result["recommendations"]) >= 1


def test_health_breakdown_has_all_components():
    analysis = build_session_analysis({"a.py": "import b", "b.py": "pass"})
    result = compute_health_score(analysis)
    breakdown = result["score_breakdown"]
    for key in ("todo_hygiene", "coupling", "dependency_density", "complexity", "security", "maintainability"):
        assert key in breakdown
