"""The triage graph.

Port of ``agent/graph.ts``. Same nodes, same names, same edges:

    START -> classify -> enrich -> propose -> human_approval
                                                   |
                              approved / edited ---+--- rejected
                                   |                       |
                                execute              log_rejection
                                   |                       |
                                  END                     END

``human_approval`` calls ``interrupt()``, so the graph must be compiled with
a checkpointer for the pause to work at all, and with the Postgres
checkpointer for the pause to survive a restart. ``build_triage_graph()``
takes an optional checkpointer; ``get_compiled_triage_graph()`` is the lazy,
cached accessor wired to Postgres.
"""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from triage_agent.checkpointer import get_checkpointer
from triage_agent.nodes.classify import classify
from triage_agent.nodes.enrich import enrich
from triage_agent.nodes.execute import execute
from triage_agent.nodes.human_approval import human_approval
from triage_agent.nodes.log_rejection import log_rejection
from triage_agent.nodes.propose import propose
from triage_agent.state import TriageState

NODE_NAMES: tuple[str, ...] = (
    "classify",
    "enrich",
    "propose",
    "human_approval",
    "execute",
    "log_rejection",
)

CompiledTriageGraph = CompiledStateGraph[TriageState, None, TriageState, TriageState]


def route_after_approval(state: TriageState) -> Literal["execute", "log_rejection"]:
    """Conditional edge after ``human_approval``: rejection branches off."""
    approval = state.get("approval")
    rejected = approval is not None and approval.decision == "rejected"
    return "log_rejection" if rejected else "execute"


def build_triage_graph(checkpointer: BaseCheckpointSaver[str] | None = None) -> CompiledTriageGraph:
    """Build and compile the triage graph, optionally with a checkpointer."""
    builder = StateGraph(TriageState)
    builder.add_node("classify", classify)
    builder.add_node("enrich", enrich)
    builder.add_node("propose", propose)
    builder.add_node("human_approval", human_approval)
    builder.add_node("execute", execute)
    builder.add_node("log_rejection", log_rejection)
    builder.add_edge(START, "classify")
    builder.add_edge("classify", "enrich")
    builder.add_edge("enrich", "propose")
    builder.add_edge("propose", "human_approval")
    builder.add_conditional_edges(
        "human_approval", route_after_approval, ["execute", "log_rejection"]
    )
    builder.add_edge("execute", END)
    builder.add_edge("log_rejection", END)
    return builder.compile(checkpointer=checkpointer)


_cached_graph: CompiledTriageGraph | None = None


def get_compiled_triage_graph() -> CompiledTriageGraph:
    """The compiled graph wired to the Postgres checkpointer. Lazy and cached."""
    global _cached_graph
    if _cached_graph is None:
        _cached_graph = build_triage_graph(get_checkpointer())
    return _cached_graph
