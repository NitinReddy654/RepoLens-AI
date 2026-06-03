"""Repository insights dashboard for RepoLens AI."""

from __future__ import annotations

import streamlit as st

import api_client


def _render_health_section(session_id: str) -> None:
    ok, health = api_client.get_repository_health(session_id)
    if not ok:
        st.warning(f"Health score unavailable: {health}")
        return

    score = health["health_score"]

    st.markdown("### Repository health")
    st.caption(
        "Weighted static-analysis score from uploaded files, coupling, TODOs, risks, and maintainability signals."
    )
    st.metric(
        label="Repository Health",
        value=f"{score}/100",
        help="Weighted static signals. See docs/health_score.md.",
    )

    st.markdown("**Top risks**")
    top = health.get("top_risks", [])
    if top:
        for i, item in enumerate(top[:3], start=1):
            st.markdown(f"{i}. `{item['filename']}` (risk score {item['risk_score']})")
    else:
        st.write("No elevated-risk files detected.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Total TODOs", health.get("total_todos", 0))
        st.markdown("**Most coupled files**")
        for row in health.get("most_coupled_files", [])[:5]:
            st.write(
                f"`{row['filename']}` - coupling {row['coupling_score']} "
                f"(in={row['in_degree']}, out={row['out_degree']})"
            )
    with col_b:
        st.markdown("**Highest risk files**")
        for row in health.get("highest_risk_files", [])[:5]:
            st.write(f"`{row['filename']}` - risk {row['risk_score']}")
        with st.expander("Score breakdown", expanded=False):
            breakdown = health.get("score_breakdown", {})
            for key, value in breakdown.items():
                if key in ("weights", "formula"):
                    continue
                st.write(f"- **{key.replace('_', ' ').title()}**: {value}/100")

    st.markdown("**Improvement recommendations**")
    for tip in health.get("recommendations", []):
        st.write(f"- {tip}")

    st.divider()


def render_insights_panel() -> None:
    session_id = st.session_state.get("active_session")
    if not session_id:
        st.info("Index a repository to view architecture intelligence and risk analytics.")
        return

    ok, insights = api_client.get_insights(session_id)
    if not ok:
        st.error(insights)
        return

    _render_health_section(session_id)

    st.subheader("Repository insights")
    st.caption(f"Session: `{insights['label']}`")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Files", insights["file_count"])
    c2.metric("Chunks", insights["chunk_count"])
    c3.metric("TODOs", insights["todo_count"])
    c4.metric("Risk signals", insights["risk_count"])
    c5.metric("Cycles", insights["circular_dependency_count"])

    left, right = st.columns(2)

    with left:
        st.markdown("**Languages detected**")
        if insights["languages"]:
            for ext, count in insights["languages"].items():
                st.write(f"`{ext or 'n/a'}`: {count} file(s)")
        else:
            st.write("No language breakdown available.")

        st.markdown("**Largest files (by lines)**")
        for row in insights.get("largest_files", [])[:8]:
            st.write(f"`{row['filename']}` - {row['line_count']} lines")

        st.markdown("**Most referenced files**")
        for row in insights.get("most_referenced_files", [])[:8]:
            st.write(f"`{row['filename']}` - {row['referenced_by_count']} importer(s)")

    with right:
        st.markdown("**Coupling hotspots**")
        for row in insights.get("coupling_ranking", [])[:8]:
            st.write(
                f"`{row['filename']}` - score {row['coupling_score']} "
                f"(in={row['in_degree']}, out={row['out_degree']})"
            )

        hints = insights.get("architecture_hints", {})
        if hints.get("entry_points"):
            st.markdown("**Likely entry points**")
            for ep in hints["entry_points"]:
                st.write(f"- `{ep}`")

        if hints.get("modules"):
            st.markdown("**Top-level modules**")
            for name, count in hints["modules"].items():
                st.write(f"- `{name}`: {count} file(s)")

    with st.expander("TODO / FIXME sample", expanded=False):
        todos = insights.get("todos_sample", [])
        if not todos:
            st.write("No TODO markers detected.")
        for item in todos:
            st.write(f"`{item['filename']}:{item['line']}` [{item['tag']}] {item['text']}")

    with st.expander("Risk signals sample", expanded=False):
        for item in insights.get("risk_signals_sample", []):
            st.write(f"`{item['filename']}` - {item['risk_type']} ({item['severity']})")

    st.divider()
    st.markdown("**Architecture overview**")
    if st.button("Generate architecture summary", type="primary"):
        with st.spinner("Synthesizing architecture overview..."):
            ok_arch, arch = api_client.get_architecture(
                session_id, st.session_state.get("model")
            )
        if ok_arch:
            st.session_state.architecture_overview = arch
        else:
            st.error(arch)

    if st.session_state.get("architecture_overview"):
        arch = st.session_state.architecture_overview
        st.markdown(arch.get("overview", ""))
        if arch.get("components"):
            st.markdown("**Components**")
            for comp in arch["components"]:
                st.write(f"- {comp}")

    st.divider()
    st.markdown("**Change impact analysis**")
    target = st.text_input("File to assess", placeholder="e.g. api/auth.py")
    if st.button("Analyze change impact") and target.strip():
        with st.spinner("Computing blast radius..."):
            ok_imp, impact = api_client.get_change_impact(session_id, target.strip())
        if not ok_imp:
            st.error(impact)
        else:
            st.info(impact["summary"])
            st.write("**Direct dependents:**", ", ".join(impact["direct_dependents"]) or "none")
            st.write(
                "**Transitive dependents:**",
                ", ".join(impact["transitive_dependents"]) or "none",
            )
            if impact.get("grounded_answer"):
                st.markdown("**Grounded analysis**")
                st.markdown(impact["grounded_answer"])
