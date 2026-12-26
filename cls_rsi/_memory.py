"""The two stores CLS-RSI writes, as text in the harness, and how replies map to them.

Fast store: one native directory skill per patch. Its frontmatter description is
the applicability condition the Target reads before deciding to load it.
Slow store: a marked region of the Target's instruction file holding the
consolidated rules, one per line. Nothing else in either file is touched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

import yaml

ALGORITHM = "cls_rsi"
PREFIX = "cls-"
_BEGIN = "<!-- CLS-RSI CORE: consolidated rules, edited only by consolidation -->"
_END = "<!-- /CLS-RSI CORE -->"
_HEADING = "## Consolidated rules"
# Written above the rules whenever the fast store holds a patch. A harness lists
# its skills as optional reading; this turns the listing into a check.
CUE = (
    "## Learned skills\n\n"
    "Before you answer, compare the task with the condition of every available "
    "skill. Load each skill whose condition holds and follow it. Do not load a "
    "skill whose condition does not hold."
)
_REGION = re.compile(r"\n*" + re.escape(_BEGIN) + r"\n(.*?)" + re.escape(_END) + r"\n?", re.DOTALL)
_RULE = re.compile(r"^- \[([A-Za-z0-9-]+)\] (.+)$")
_FRONTMATTER = re.compile(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.DOTALL)


class ProposalError(ValueError):
    """A Worker reply that cannot be applied; the incumbent is kept."""


@dataclass(frozen=True)
class Patch:
    """One scoped rule of the fast store."""

    name: str
    condition: str
    procedure: str
    context: str
    step: int
    sources: tuple[str, ...] = ()

    def render(self) -> str:
        meta = {
            "name": self.name,
            "description": self.condition,
            "flashrsi": {
                "algorithm": ALGORITHM,
                "context": self.context,
                "step": self.step,
                "source_task_ids": list(self.sources),
            },
        }
        front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=10**6)
        return f"---\n{front}---\n{self.procedure.strip()}\n"


@dataclass
class Credit:
    """What the recorded executions say about one patch."""

    tasks: dict[str, bool] = field(default_factory=dict)
    helped: set = field(default_factory=set)
    harmed: set = field(default_factory=set)

    @property
    def support(self) -> int:
        """Table 6 counts distinct solved tasks, including the originating examples."""
        return sum(self.tasks.values())

    @property
    def eligible(self) -> bool:
        return self.support >= 3 and len(self.helped) >= len(self.harmed)


def skill_path(root: str, name: str) -> str:
    return f"{root}/{name}/SKILL.md"


def read_patches(files: dict[str, str], root: str) -> dict[str, Patch]:
    """The patches this algorithm manages, by name; other skills are left alone."""
    patches = {}
    for path, text in files.items():
        if not path.startswith(root + "/") or not path.endswith("/SKILL.md"):
            continue
        match = _FRONTMATTER.match(text)
        if not match:
            continue
        try:
            meta = yaml.safe_load(match[1])
        except yaml.YAMLError:
            continue
        provenance = meta.get("flashrsi") if isinstance(meta, dict) else None
        if not isinstance(provenance, dict) or provenance.get("algorithm") != ALGORITHM:
            continue
        name = path[len(root) + 1 : -len("/SKILL.md")]
        patches[name] = Patch(
            name=name,
            condition=str(meta.get("description", "")),
            procedure=text[match.end() :].strip(),
            context=str(provenance.get("context", "")),
            step=int(provenance.get("step", 0)),
            sources=tuple(provenance.get("source_task_ids") or ()),
        )
    return patches


def read_core(text: str) -> dict[str, str]:
    """Consolidated rules by id, in file order."""
    match = _REGION.search(text)
    rules = {}
    if match:
        for line in match[1].splitlines():
            rule = _RULE.match(line.strip())
            if rule:
                rules[rule[1]] = rule[2]
    return rules


def write_core(text: str, rules: dict[str, str], *, cue: bool = False) -> str:
    """Replace the marked region; with no rules and no cue the region is removed."""
    body = _REGION.sub("\n", text).rstrip("\n")
    parts = []
    if cue:
        parts.append(CUE)
    if rules:
        lines = "\n".join(f"- [{key}] {_line(value)}" for key, value in rules.items())
        parts.append(f"{_HEADING}\n\n{lines}")
    if not parts:
        return body + "\n"
    region = "\n\n".join(parts)
    return f"{body}\n\n{_BEGIN}\n{region}\n{_END}\n"


def next_rule_id(rules) -> str:
    used = [int(key[1:]) for key in rules if re.fullmatch(r"r\d+", key)]
    return f"r{max(used, default=0) + 1}"


def slug(name) -> str:
    """A directory-safe patch name carrying this algorithm's prefix."""
    if not isinstance(name, str):
        raise ProposalError("a patch needs a name")
    text = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    text = text.removeprefix(PREFIX.rstrip("-")).strip("-")[:40].strip("-")
    if not text:
        raise ProposalError("a patch needs a name with letters or digits")
    return PREFIX + text


def parse_json(reply: str) -> dict:
    """The JSON object a prompt asked for, with or without a code fence around it."""
    fence = re.search(r"```(?:[\w-]+)?[ \t]*\r?\n(.*)\r?\n```", reply, flags=re.DOTALL)
    text = fence[1] if fence else reply
    try:
        value = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ProposalError("reply is not a JSON object") from None
        try:
            value = json.loads(text[start : end + 1])
        except ValueError:
            raise ProposalError("reply is not a JSON object") from None
    if not isinstance(value, dict):
        raise ProposalError("reply is not a JSON object")
    return value


def text_field(item, key, limit) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ProposalError(f"an edit needs a non-empty {key}")
    value = value.strip()
    if len(value) > limit:
        raise ProposalError(f"{key} exceeds {limit} characters")
    return value


def tokens(trajectory) -> int | None:
    """Model tokens one execution used, where the harness reports them per call."""
    calls = (trajectory.usage or {}).get("model_calls")
    if not calls:
        return None
    total = 0
    for call in calls:
        usage = call.get("usage") or {}
        if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
            return None
        total += usage["prompt_tokens"] + usage["completion_tokens"]
    return total


def loaded(trajectory, names) -> list[str]:
    """Only count explicit MiniAgent read_skill calls, never catalog or prose mentions."""
    used = set()
    for message in trajectory.messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            if function.get("name") != "read_skill":
                continue
            args = function.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            if isinstance(args, Mapping) and isinstance(args.get("skill"), str):
                used.add(args["skill"])
    return sorted(used.intersection(names))


def _line(text: str) -> str:
    return " ".join(str(text).split())
