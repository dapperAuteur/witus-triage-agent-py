"""The prompts are the TypeScript prompts, character for character.

When the TypeScript agent is checked out next to this repo, these tests read
each ``SYSTEM_PROMPT`` template literal straight from its ``.ts`` file and
compare it with the Python string. The rule applied to the literal is the
JavaScript one: a backslash before a newline is a line continuation and is
removed. The one interpolation the prompts use (the SMS category list in
propose.ts) is filled in from the TypeScript ``SMS_ESCALATION_CATEGORIES``
array, which is checked against the Python tuple first. Skipped when the
sibling repo is absent.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from langchain_core.tools import BaseTool

from triage_agent import fail_soft
from triage_agent.nodes import classify, propose
from triage_agent.schemas import SMS_ESCALATION_CATEGORIES
from triage_agent.tools import (
    draft_reply,
    escalate_sms,
    get_product_status,
    search_past_submissions,
    tag_and_file,
)

TS_AGENT = Path(__file__).resolve().parents[2] / "witus-triage-agent" / "agent"


def ts_source(relative: str) -> str:
    path = TS_AGENT / relative
    if not path.exists():
        pytest.skip(f"TypeScript agent not checked out next to this repo: {path}")
    return path.read_text(encoding="utf-8")


def ts_sms_escalation_categories() -> tuple[str, ...]:
    source = ts_source("schemas.ts")
    match = re.search(r"SMS_ESCALATION_CATEGORIES = \[(.*?)\]", source, re.DOTALL)
    assert match, "no SMS_ESCALATION_CATEGORIES array in schemas.ts"
    return tuple(re.findall(r'"([^"]+)"', match.group(1)))


# The interpolations a TypeScript prompt may contain, and their JavaScript
# values. Anything else fails the test, so a new one is compared by hand.
def ts_interpolations() -> dict[str, str]:
    categories = ts_sms_escalation_categories()
    return {'${SMS_ESCALATION_CATEGORIES.join(" or ")}': " or ".join(categories)}


def ts_system_prompt(relative: str) -> str:
    source = ts_source(relative)
    match = re.search(r"const SYSTEM_PROMPT = `(.*?)`;", source, re.DOTALL)
    assert match, f"no SYSTEM_PROMPT template literal in {relative}"
    literal = match.group(1)
    if "${" in literal:
        for expression, value in ts_interpolations().items():
            literal = literal.replace(expression, value)
    assert "${" not in literal, "prompt has an unknown interpolation; compare by hand"
    return literal.replace("\\\n", "")


def test_sms_escalation_categories_match_typescript() -> None:
    assert ts_sms_escalation_categories() == SMS_ESCALATION_CATEGORIES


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
    source = ts_source("fail-soft.ts")
    assert f"'{fail_soft.CLASSIFY_FAILSOFT_PREFIX}'" in source
    assert f'"{fail_soft.PROPOSE_FAILSOFT_PREFIX}"' in source
    assert f'"{fail_soft.DRAFT_FAILSOFT_CITATION_PREFIX}"' in source
    # classify.py still exposes the prefix, as classify.ts re-exports it.
    assert classify.CLASSIFY_FAILSOFT_PREFIX == fail_soft.CLASSIFY_FAILSOFT_PREFIX


def test_sms_downgrade_note_matches_typescript() -> None:
    source = ts_source("nodes/propose.ts")
    match = re.search(r"SMS_DOWNGRADE_NOTE =\s*`(.*?)` \+\s*\"([^\"]*)\";", source, re.DOTALL)
    assert match, "no SMS_DOWNGRADE_NOTE in propose.ts"
    categories = ts_sms_escalation_categories()
    expected = match.group(1).replace(
        '${SMS_ESCALATION_CATEGORIES.join(" and ")}', " and ".join(categories)
    ) + match.group(2)
    assert expected == propose.SMS_DOWNGRADE_NOTE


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
