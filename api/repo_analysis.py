"""Static repository analysis for RepoLens AI.

Computes import relationships, coupling, TODO markers, risk signals, and
repository health inputs over uploaded source files.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .ingestion import extension_of
from .logging_config import get_logger

logger = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #
_TODO_PATTERN = re.compile(
    r"(?:#\s*|//\s*|/\*\s*|\*\s*)(TODO|FIXME|HACK|XXX|BUG)\s*:?\s*(.+)",
    re.IGNORECASE,
)

_PY_IMPORT = re.compile(
    r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))",
    re.MULTILINE,
)
_JS_IMPORT = re.compile(
    r"""(?:import\s+.*?from\s+['"]([^'"]+)['"]|require\s*\(\s*['"]([^'"]+)['"]\s*\))""",
    re.MULTILINE,
)

_SECURITY_FILENAME = re.compile(
    r"(secret|credential|password|token|\.env|keyring|auth)",
    re.IGNORECASE,
)
_SECURITY_CONTENT = re.compile(
    r"(api[_-]?key|password\s*=|secret\s*=|AWS_|PRIVATE_KEY)",
    re.IGNORECASE,
)

_ENTRY_HINTS = ("main.py", "app.py", "index.js", "index.ts", "server.py", "manage.py", "__init__.py")


@dataclass
class FileProfile:
    filename: str
    extension: str
    size_bytes: int
    line_count: int
    imports: List[str] = field(default_factory=list)
    imported_by: List[str] = field(default_factory=list)
    todo_count: int = 0
    todos: List[Dict[str, Any]] = field(default_factory=list)
    risk_flags: List[str] = field(default_factory=list)


def _normalize_module_ref(ref: str, known_files: Set[str]) -> Optional[str]:
    """Map an import path to a filename in the session when possible."""
    ref = ref.strip().strip("./")
    if not ref:
        return None

    candidates = [
        ref.replace(".", "/") + ext
        for ext in (".py", ".js", ".ts", ".tsx", ".jsx", "")
    ]
    candidates += [ref, ref + ".py", ref + ".js", ref + ".ts"]

    for candidate in candidates:
        if candidate in known_files:
            return candidate
        # Match by basename
        base = candidate.split("/")[-1]
        for known in known_files:
            if known.endswith("/" + base) or known == base:
                return known
    return None


def _extract_imports(filename: str, text: str) -> List[str]:
    ext = extension_of(filename)
    refs: List[str] = []
    if ext == ".py":
        for match in _PY_IMPORT.finditer(text):
            refs.append(match.group(1) or match.group(2) or "")
    elif ext in {".js", ".jsx", ".ts", ".tsx"}:
        for match in _JS_IMPORT.finditer(text):
            refs.append(match.group(1) or match.group(2) or "")
    return [r for r in refs if r]


def _extract_todos(filename: str, text: str) -> List[Dict[str, Any]]:
    items = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        match = _TODO_PATTERN.search(line)
        if match:
            items.append(
                {
                    "filename": filename,
                    "line": line_no,
                    "tag": match.group(1).upper(),
                    "text": match.group(2).strip()[:200],
                }
            )
    return items


def _risk_flags(filename: str, text: str, line_count: int, import_count: int) -> List[str]:
    flags: List[str] = []
    if line_count > 400:
        flags.append("large_file")
    if import_count > 15:
        flags.append("high_import_count")
    if _SECURITY_FILENAME.search(filename):
        flags.append("security_sensitive_name")
    if _SECURITY_CONTENT.search(text):
        flags.append("possible_secret_in_content")
    if text.count("eval(") or text.count("exec("):
        flags.append("dynamic_execution")
    return flags


def analyze_file(filename: str, raw_bytes: bytes) -> Tuple[FileProfile, str]:
    """Return a file profile and decoded text for chunking."""
    text = raw_bytes.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    imports = _extract_imports(filename, text)
    todos = _extract_todos(filename, text)
    flags = _risk_flags(filename, text, len(lines), len(imports))

    profile = FileProfile(
        filename=filename,
        extension=extension_of(filename),
        size_bytes=len(raw_bytes),
        line_count=len(lines),
        imports=imports,
        todo_count=len(todos),
        todos=todos,
        risk_flags=flags,
    )
    return profile, text


def build_session_analysis(file_contents: Dict[str, str]) -> Dict[str, Any]:
    """
    Build a session-level analysis snapshot from filename -> text mapping.

    Used after ingestion to populate the insights dashboard and specialized RAG.
    """
    known = set(file_contents.keys())
    profiles: Dict[str, FileProfile] = {}

    for filename, text in file_contents.items():
        lines = text.splitlines()
        imports = _extract_imports(filename, text)
        todos = _extract_todos(filename, text)
        flags = _risk_flags(filename, text, len(lines), len(imports))
        profiles[filename] = FileProfile(
            filename=filename,
            extension=extension_of(filename),
            size_bytes=len(text.encode("utf-8")),
            line_count=len(lines),
            imports=imports,
            todo_count=len(todos),
            todos=todos,
            risk_flags=flags,
        )

    # Resolve import edges between known files
    graph: Dict[str, List[str]] = defaultdict(list)
    reverse: Dict[str, List[str]] = defaultdict(list)

    for filename, profile in profiles.items():
        for ref in profile.imports:
            target = _normalize_module_ref(ref, known)
            if target and target != filename and target not in graph[filename]:
                graph[filename].append(target)
                reverse[target].append(filename)
                profile.imported_by = list(set(reverse[target]))

    # Coupling score = in-degree + out-degree
    coupling: List[Dict[str, Any]] = []
    for filename, profile in profiles.items():
        out_deg = len(graph.get(filename, []))
        in_deg = len(reverse.get(filename, []))
        score = in_deg + out_deg
        if score > 0:
            coupling.append(
                {
                    "filename": filename,
                    "in_degree": in_deg,
                    "out_degree": out_deg,
                    "coupling_score": score,
                }
            )
    coupling.sort(key=lambda x: x["coupling_score"], reverse=True)

    # Circular dependencies (simple cycle detection on small graphs)
    cycles = _find_cycles(graph)

    # Aggregates
    all_todos: List[Dict[str, Any]] = []
    all_risks: List[Dict[str, Any]] = []
    languages: Dict[str, int] = defaultdict(int)

    for filename, profile in profiles.items():
        languages[profile.extension] += 1
        all_todos.extend(profile.todos)
        for flag in profile.risk_flags:
            all_risks.append(
                {
                    "filename": filename,
                    "risk_type": flag,
                    "severity": "high" if "secret" in flag or "security" in flag else "medium",
                }
            )

    largest = sorted(
        [
            {
                "filename": p.filename,
                "line_count": p.line_count,
                "size_bytes": p.size_bytes,
            }
            for p in profiles.values()
        ],
        key=lambda x: x["line_count"],
        reverse=True,
    )[:10]

    most_referenced = sorted(
        [{"filename": f, "referenced_by_count": len(reverse.get(f, []))} for f in known],
        key=lambda x: x["referenced_by_count"],
        reverse=True,
    )[:10]

    # Architecture hints: directory groupings + likely entry points
    modules: Dict[str, List[str]] = defaultdict(list)
    for filename in known:
        parts = filename.split("/")
        module = parts[0] if len(parts) > 1 else "(root)"
        modules[module].append(filename)

    entry_points = [f for f in known if f.endswith(_ENTRY_HINTS) or f in _ENTRY_HINTS]

    return {
        "file_count": len(known),
        "languages": dict(languages),
        "dependency_graph": {k: v for k, v in graph.items() if v},
        "reverse_dependencies": {k: v for k, v in reverse.items() if v},
        "coupling_ranking": coupling[:15],
        "circular_dependencies": cycles,
        "todos": all_todos[:50],
        "todo_count": len(all_todos),
        "risk_signals": all_risks[:30],
        "largest_files": largest,
        "most_referenced_files": [m for m in most_referenced if m["referenced_by_count"] > 0][:10],
        "architecture_hints": {
            "modules": {k: len(v) for k, v in modules.items()},
            "entry_points": entry_points,
            "layered_paths": _infer_layers(known),
        },
    }


def _infer_layers(filenames: Set[str]) -> Dict[str, List[str]]:
    """Heuristic layering based on common directory names."""
    layers = {"api": [], "ui": [], "data": [], "config": [], "tests": [], "other": []}
    for name in filenames:
        lower = name.lower()
        if any(x in lower for x in ("test", "spec", "__tests__")):
            layers["tests"].append(name)
        elif any(x in lower for x in ("api/", "routes", "controller", "handler")):
            layers["api"].append(name)
        elif any(x in lower for x in ("app/", "ui/", "component", "view", "page")):
            layers["ui"].append(name)
        elif any(x in lower for x in ("db", "model", "repository", "dao", "migration")):
            layers["data"].append(name)
        elif any(x in lower for x in (".env", "config", "settings", "yaml", "yml")):
            layers["config"].append(name)
        else:
            layers["other"].append(name)
    return {k: v[:20] for k, v in layers.items() if v}


def _find_cycles(graph: Dict[str, List[str]]) -> List[List[str]]:
    """Detect cycles up to length 4 for local-scale uploaded repositories."""
    cycles: List[List[str]] = []
    visited: Set[str] = set()

    def dfs(node: str, path: List[str]) -> None:
        if node in path:
            idx = path.index(node)
            cycle = path[idx:] + [node]
            if len(cycle) <= 5 and cycle not in cycles:
                cycles.append(cycle)
            return
        if len(path) > 4:
            return
        path.append(node)
        for neighbor in graph.get(node, []):
            dfs(neighbor, path)
        path.pop()

    for start in graph:
        if start not in visited:
            dfs(start, [])
            visited.add(start)
    return cycles[:10]


def format_analysis_context(analysis: Dict[str, Any]) -> str:
    """Serialize analysis into a compact context block for LLM prompts."""
    if not analysis:
        return ""

    lines = [
        "## Repository static analysis (computed at ingest)",
        f"- Files indexed: {analysis.get('file_count', 0)}",
        f"- Languages: {analysis.get('languages', {})}",
        f"- TODO/FIXME count: {analysis.get('todo_count', 0)}",
    ]

    hints = analysis.get("architecture_hints", {})
    if hints.get("entry_points"):
        lines.append(f"- Likely entry points: {', '.join(hints['entry_points'][:8])}")
    if hints.get("modules"):
        lines.append(f"- Top-level modules: {hints['modules']}")

    coupling = analysis.get("coupling_ranking", [])[:5]
    if coupling:
        lines.append("- Most coupled files:")
        for item in coupling:
            lines.append(
                f"  - {item['filename']} (in={item['in_degree']}, out={item['out_degree']})"
            )

    cycles = analysis.get("circular_dependencies", [])
    if cycles:
        lines.append(f"- Circular dependency chains detected: {len(cycles)}")

    risks = analysis.get("risk_signals", [])[:5]
    if risks:
        lines.append("- Risk signals (sample):")
        for r in risks:
            lines.append(f"  - {r['filename']}: {r['risk_type']}")

    return "\n".join(lines)


def get_change_impact(analysis: Dict[str, Any], target_file: str) -> Dict[str, Any]:
    """Return files that may be affected if ``target_file`` changes."""
    reverse = analysis.get("reverse_dependencies", {})
    forward = analysis.get("dependency_graph", {})

    # Fuzzy match basename
    resolved = target_file
    if target_file not in reverse and target_file not in forward:
        base = target_file.split("/")[-1]
        for key in set(list(reverse.keys()) + list(forward.keys())):
            if key.endswith(base) or key == base:
                resolved = key
                break

    direct_dependents = reverse.get(resolved, [])
    direct_dependencies = forward.get(resolved, [])
    transitive: Set[str] = set()

    def collect_dependents(node: str, depth: int = 0) -> None:
        if depth > 3:
            return
        for dep in reverse.get(node, []):
            if dep not in transitive:
                transitive.add(dep)
                collect_dependents(dep, depth + 1)

    collect_dependents(resolved)

    return {
        "target_file": resolved,
        "direct_dependents": direct_dependents,
        "direct_dependencies": direct_dependencies,
        "transitive_dependents": sorted(transitive - set(direct_dependents)),
        "summary": (
            f"Changing `{resolved}` may affect {len(direct_dependents)} direct dependent(s) "
            f"and {len(transitive)} transitive dependent(s)."
        ),
    }


# --------------------------------------------------------------------------- #
# Repository Health Score (0-100)
# --------------------------------------------------------------------------- #
# Weighted component model documented in docs/health_score.md
_HEALTH_WEIGHTS = {
    "todo_hygiene": 0.20,
    "coupling": 0.20,
    "dependency_density": 0.15,
    "complexity": 0.20,
    "security": 0.15,
    "maintainability": 0.10,
}


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 1)


def _file_risk_ranking(analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rank files by combined static risk signals for top-risk reporting."""
    scores: Dict[str, float] = defaultdict(float)

    for signal in analysis.get("risk_signals", []):
        filename = signal["filename"]
        severity = signal.get("severity", "medium")
        scores[filename] += 3.0 if severity == "high" else 1.5

    for item in analysis.get("coupling_ranking", [])[:10]:
        scores[item["filename"]] += float(item["coupling_score"]) * 0.4

    for item in analysis.get("largest_files", [])[:5]:
        lines = item.get("line_count", 0)
        if lines > 400:
            scores[item["filename"]] += 2.0
        elif lines > 250:
            scores[item["filename"]] += 1.0

    todo_by_file: Dict[str, int] = defaultdict(int)
    for todo in analysis.get("todos", []):
        todo_by_file[todo["filename"]] += 1
    for filename, count in todo_by_file.items():
        scores[filename] += min(3.0, count * 0.8)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [
        {"filename": filename, "risk_score": round(score, 1)}
        for filename, score in ranked[:10]
        if score > 0
    ]


def _build_recommendations(
    breakdown: Dict[str, float],
    analysis: Dict[str, Any],
) -> List[str]:
    """Actionable recommendations from the weakest score components."""
    tips: List[str] = []
    ordered = sorted(breakdown.items(), key=lambda x: x[1])

    for component, score in ordered[:3]:
        if score >= 75:
            continue
        if component == "todo_hygiene":
            tips.append(
                f"Resolve or ticket {analysis.get('todo_count', 0)} TODO/FIXME markers "
                "to improve maintainability."
            )
        elif component == "coupling":
            top = analysis.get("coupling_ranking", [])[:1]
            if top:
                tips.append(
                    f"Refactor `{top[0]['filename']}` - highest coupling "
                    f"(score {top[0]['coupling_score']})."
                )
            else:
                tips.append("Reduce cross-module imports to lower coupling.")
        elif component == "dependency_density":
            tips.append(
                "Dependency density is high; consider module boundaries or facade layers."
            )
        elif component == "complexity":
            large = analysis.get("largest_files", [])[:1]
            if large:
                tips.append(
                    f"Split `{large[0]['filename']}` ({large[0]['line_count']} lines) "
                    "into smaller modules."
                )
        elif component == "security":
            tips.append(
                "Review security-sensitive files; move secrets to environment variables."
            )
        elif component == "maintainability":
            tips.append(
                "Address large/high-impact files first to limit change blast radius."
            )

    cycles = analysis.get("circular_dependencies", [])
    if cycles and len(tips) < 5:
        tips.append(
            f"Break {len(cycles)} circular dependency chain(s) to improve testability."
        )

    if not tips:
        tips.append("Repository health looks solid - keep monitoring TODOs and coupling over time.")
    return tips[:5]


def compute_health_score(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute a 0-100 Repository Health Score from static analysis.

    Each component is scored 0-100 (higher is healthier), then combined with fixed
    weights. See docs/health_score.md for the full formula.
    """
    file_count = max(analysis.get("file_count", 1), 1)
    todo_count = analysis.get("todo_count", 0)
    coupling = analysis.get("coupling_ranking", [])
    risks = analysis.get("risk_signals", [])
    largest = analysis.get("largest_files", [])
    graph = analysis.get("dependency_graph", {})
    cycles = analysis.get("circular_dependencies", [])

    # TODO hygiene: -3 points per TODO, capped at 60 point penalty
    todo_score = _clamp_score(100 - min(60, todo_count * 3))

    # Coupling: penalize average coupling among ranked files
    if coupling:
        avg_coupling = sum(c["coupling_score"] for c in coupling) / len(coupling)
        coupling_score = _clamp_score(100 - min(70, avg_coupling * 7))
    else:
        coupling_score = 100.0

    # Dependency density: directed edges per file
    edge_count = sum(len(v) for v in graph.values())
    density = edge_count / file_count
    dependency_score = _clamp_score(100 - min(65, density * 12))

    # Complexity: large files (>400 lines) and circular deps
    large_count = sum(1 for f in largest if f.get("line_count", 0) > 400)
    complexity_penalty = large_count * 10 + len(cycles) * 8
    complexity_score = _clamp_score(100 - min(80, complexity_penalty))

    # Security: weighted risk signal severities
    high_count = sum(1 for r in risks if r.get("severity") == "high")
    med_count = sum(1 for r in risks if r.get("severity") == "medium")
    security_score = _clamp_score(100 - high_count * 12 - med_count * 4)

    # Maintainability: largest file line count as proxy for change risk
    maintainability_score = 100.0
    if largest:
        top_lines = largest[0].get("line_count", 0)
        if top_lines > 600:
            maintainability_score = 55.0
        elif top_lines > 400:
            maintainability_score = 75.0
        elif top_lines > 250:
            maintainability_score = 88.0

    breakdown = {
        "todo_hygiene": todo_score,
        "coupling": coupling_score,
        "dependency_density": dependency_score,
        "complexity": complexity_score,
        "security": security_score,
        "maintainability": maintainability_score,
    }

    health_score = round(
        sum(breakdown[k] * _HEALTH_WEIGHTS[k] for k in _HEALTH_WEIGHTS),
        0,
    )
    health_score = int(max(0, min(100, health_score)))

    top_risks = _file_risk_ranking(analysis)[:3]
    file_risk_list = _file_risk_ranking(analysis)

    return {
        "health_score": health_score,
        "top_risks": top_risks,
        "score_breakdown": {
            **breakdown,
            "weights": _HEALTH_WEIGHTS,
            "formula": "sum(component_score * weight) for each component",
        },
        "recommendations": _build_recommendations(breakdown, analysis),
        "total_todos": todo_count,
        "most_coupled_files": coupling[:5],
        "highest_risk_files": file_risk_list[:5],
    }
