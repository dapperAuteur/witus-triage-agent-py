"""The prompts are the TypeScript prompts, character for character.

When the TypeScript agent is checked out next to this repo, these tests read
each ``SYSTEM_PROMPT`` template literal straight from its ``.ts`` file and
compare it with the Python string. The rule applied to the literal is the
JavaScript one: a backslash before a newline is a line continuation and is
removed. Skipped when the sibling repo is absent.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from langchain_core.tools import BaseTool

from triage_agent.nodes import classify, propose
from triage_agent.tools import (
    draft_reply,
    escalate_sms,
    get_product_status,
    search_past_submissions,
    tag_and_file,
)

TS_AGENT = Path(__file__).resolve().parents[2] / "witus-triage-agent" / "agent"


def ts_system_prompt(relative: str) -> str:
    path = TS_AGENT / relative
    if not path.exists():
        pytest.skip(f"TypeScript agent not checked out next to this repo: {path}")
    source = path.read_text(encoding="utf-8")
    match = re.search(r"const SYSTEM_PROMPT = `(.*?)`;", source, re.DOTALL)
    assert match, f"no SYSTEM_PROMPT template literal in {path}"
    literal = match.group(1)
    assert "${" not in literal, "prompt has interpolation; compare by hand"
    return literal.replace("\\\n", "")


@pytest.mark.parametrize(
    ("relative", "python_prompt"),
    [
        ("nodes/classify.ts", classify.SYSTEM_PROMPT),
        ("nodes/propose.ts", propose.SYSTEM_PROMPT),
        ("tools/draftReply.ts", draft_reply.SYSTEM_PROMPT),
    ],
)
def test_system_prompt_matches_typescript(relative: str, python_prompt: str) -> None:
    assert python_prompt == ts_system_prompt(relative)


def test_failsoft_prefix_matches_typescript() -> None:
    path = TS_AGENT / "nodes" / "classify.ts"
    if not path.exists():
        pytest.skip("TypeScript agent not checked out next to this repo")
    assert f"'{classify.CLASSIFY_FAILSOFT_PREFIX}'" in path.read_text(encoding="utf-8")


def ts_tool_description(relative: str) -> str:
    """The `description:` of the `tool(...)` call, joined the way JS joins `"a" + "b"`."""
    path = TS_AGENT / relative
    if not path.exists():
        pytest.skip(f"TypeScript agent not checked out next to this repo: {path}")
    source = path.read_text(encoding="utf-8")
    tool_call = source[source.rindex("= tool(") :]
    match = re.search(r'description:\s*((?:"[^"]*"\s*\+?\s*)+),', tool_call)
    assert match, f"no tool description in {path}"
    return "".join(re.findall(r'"([^"]*)"', match.group(1)))


@pytest.mark.parametrize(
    ("relative", "tool"),
    [
        ("tools/draftReply.ts", draft_reply.draft_reply),
        ("tools/escalateSms.ts", escalate_sms.escalate_sms),
        ("tools/getProductStatus.ts", get_product_status.get_product_status),
        ("tools/searchPastSubmissions.ts", search_past_submissions.search_past_submissions),
        ("tools/tagAndFile.ts", tag_and_file.tag_and_file),
    ],
)
def test_tool_name_and_description_match_typescript(relative: str, tool: BaseTool) -> None:
    assert tool.description == ts_tool_description(relative)
    source = (TS_AGENT / relative).read_text(encoding="utf-8")
    assert f'name: "{tool.name}"' in source
