# Repository Health Score

RepoLens AI computes a **Repository Health Score** from **0 to 100** using only
static analysis produced at ingest time (no extra LLM calls).

The score is designed for explainable comparison across RepoLens uploads and
for prioritizing files that deserve review first.

## Formula

```
health_score = round(sum(component_score * weight))
```

Each component is scored **0-100** where **100 = healthiest**. Six components
are weighted and summed:

| Component | Weight | What it measures |
| --------- | ------ | ---------------- |
| `todo_hygiene` | 20% | TODO / FIXME / HACK markers |
| `coupling` | 20% | Average coupling score across ranked files |
| `dependency_density` | 15% | Import edges per file (graph density) |
| `complexity` | 20% | Large files (>400 lines) + circular dependencies |
| `security` | 15% | Security-related risk signals |
| `maintainability` | 10% | Size of the largest file (change-impact proxy) |

## Component calculations

### 1. TODO hygiene (`todo_hygiene`)

```
score = 100 - min(60, todo_count * 3)
```

Each TODO/FIXME/HACK costs 3 points, capped at a 60-point penalty.

### 2. Coupling (`coupling`)

```
avg = mean(coupling_score) over coupling_ranking
score = 100 - min(70, avg * 7)
```

Coupling score per file = in-degree + out-degree from the import graph.

### 3. Dependency density (`dependency_density`)

```
density = total_import_edges / file_count
score = 100 - min(65, density * 12)
```

Higher density suggests tightly interconnected modules.

### 4. Complexity (`complexity`)

```
penalty = (files_over_400_lines * 10) + (circular_dependency_chains * 8)
score = 100 - min(80, penalty)
```

### 5. Security (`security`)

```
score = 100 - (high_severity_risks * 12) - (medium_severity_risks * 4)
```

Risk signals come from filename heuristics, secret-like content, `eval`/`exec`, etc.

### 6. Maintainability (`maintainability`)

Based on the **largest file** by line count:

| Largest file lines | Score |
| ------------------ | ----- |
| <= 250 | 100 |
| 251-400 | 88 |
| 401-600 | 75 |
| > 600 | 55 |

## Top risks

Per-file risk ranking combines:

- Security signal severity (+3 high, +1.5 medium per signal)
- Coupling score (* 0.4)
- Large file penalty (+2 if >400 lines, +1 if >250)
- TODO count (up to +3 per file)

The top 3 files by combined risk score are returned as `top_risks`.

## API

**Service liveness** (unchanged): `GET /health`

**Repository health** (requires an ingested session):

`GET /sessions/{session_id}/health`

Returns `health_score`, `top_risks`, `score_breakdown`, `recommendations`, plus
supporting lists (`total_todos`, `most_coupled_files`, `highest_risk_files`).
