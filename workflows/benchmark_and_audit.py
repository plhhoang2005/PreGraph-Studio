"""Dynamic multi-agent workflow to audit models, PoC edge cases, and UI before thesis defense."""

AUDIT_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "area": {"type": "string"},
        "passed": {"type": "boolean"},
        "findings": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["area", "passed", "findings", "risks"],
}

AUDIT_TASKS = [
    {
        "area": "Data Leakage & Directed GNN Audit",
        "instructions": (
            "Read GEMINI.md, .agents/rules/ml-experiment-guardrails.md, and .agents/skills/training-directed-gnn/SKILL.md. "
            "Inspect src/embedder.py, src/models.py, src/train_eval.py, and artifacts/metrics.json. "
            "Verify: (1) Message Passing uses train_edge_index only (no Val/Test leakage), "
            "(2) DirectedEdgeDecoder is asymmetric [z_a, z_b, z_a - z_b, z_a * z_b], "
            "(3) 50% reversed negative samples (B, A) are included, and "
            "(4) Run python .agents/skills/training-directed-gnn/scripts/audit_metrics.py --metrics artifacts/metrics.json."
        ),
    },
    {
        "area": "Pairwise PoC & Cold-Start Edge Cases",
        "instructions": (
            "Read .agents/skills/building-pregraph-studio/SKILL.md and inspect src/predictor.py. "
            "Verify pairwise prediction behavior on 4 cases: forward prerequisite pair, reversed non-prerequisite pair, "
            "independent pair, and unseen cold-start concept using Top-K Cosine Bridge + Skip Connection. "
            "Confirm P(A->B) != P(B->A) for asymmetric pairs."
        ),
    },
    {
        "area": "Semi-Automatic Concept Map & DAG Check",
        "instructions": (
            "Read .agents/skills/building-pregraph-studio/SKILL.md and inspect app.py. "
            "Verify Tab 1 (4x4 metrics comparison), Tab 2 (PoC direction prediction), and Tab 3 "
            "(PyVis suggested dashed orange edges vs approved solid green edges, Approve/Reverse/Reject/Add actions, "
            "DAG cycle detector, and JSON/CSV/HTML export). Also run validate_dag.py on data/nodes.csv and data/edges.csv."
        ),
    },
]

phase("Parallel Technical Audit")
log("Running 3 independent technical audits in parallel...")

audit_results = await parallel(
    AUDIT_TASKS,
    lambda task: agent(
        prompt=task["instructions"],
        schema=AUDIT_ITEM_SCHEMA,
        role=task["area"],
    ),
)

phase("Synthesize Defense Brief")
report_status = await agent(
    prompt=(
        "Read .agents/skills/coaching-defense/SKILL.md.\n"
        "Synthesize the 3 audit results below into a clean Vietnamese defense preparation report at "
        "d:/DoAnCN/docs/audit_report.md (following No-Code Concept Mentoring: clear architectural flow, "
        "4x4 metrics table from artifacts/metrics.json, pass/fail status, and top 5 defense Q&A).\n\n"
        f"Audit results:\n{audit_results}"
    ),
    schema={
        "type": "object",
        "properties": {
            "report_path": {"type": "string"},
            "overall_passed": {"type": "boolean"},
            "highlights": {"type": "string"},
        },
        "required": ["report_path", "overall_passed", "highlights"],
    },
    role="Synthesize Defense Brief",
)

log(f"Audit report ready: {report_status}")
