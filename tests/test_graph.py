"""Graph wiring and routing: same nodes, same edges, same conditional route."""

from __future__ import annotations

import pytest

from triage_agent.graph import NODE_NAMES, build_triage_graph, route_after_approval
from triage_agent.schemas import Approval
from triage_agent.state import TriageState


def test_nodes_match_typescript_graph() -> None:
    graph = build_triage_graph().get_graph()
    names = set(graph.nodes) - {"__start__", "__end__"}
    assert names == set(NODE_NAMES)
    assert NODE_NAMES == (
        "classify",
        "enrich",
        "propose",
        "human_approval",
        "execute",
        "log_rejection",
    )


def test_edges_match_typescript_graph() -> None:
    graph = build_triage_graph().get_graph()
    edges = {(e.source, e.target, e.conditional) for e in graph.edges}
    assert edges == {
        ("__start__", "classify", False),
        ("classify", "enrich", False),
        ("enrich", "propose", False),
        ("propose", "human_approval", False),
        ("human_approval", "execute", True),
        ("human_approval", "log_rejection", True),
        ("execute", "__end__", False),
        ("log_rejection", "__end__", False),
    }


def approval(decision: str) -> Approval:
    return Approval.model_validate({"decision": decision, "decidedAt": "t"})


@pytest.mark.parametrize(
    ("decision", "target"),
    [("approved", "execute"), ("edited", "execute"), ("rejected", "log_rejection")],
)
def test_route_after_approval(decision: str, target: str) -> None:
    state: TriageState = {"approval": approval(decision)}
    assert route_after_approval(state) == target


def test_route_without_approval_goes_to_execute_like_typescript() -> None:
    # `state.approval?.decision === "rejected"` is false when approval is
    # undefined, so the TypeScript route picks execute. Same here.
    assert route_after_approval({}) == "execute"
    assert route_after_approval({"approval": None}) == "execute"
