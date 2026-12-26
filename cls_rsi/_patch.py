"""Validate Worker edits to MiniAgent tools and middleware without importing them.

What a proposal may contain (the "code" object of a reflection reply):

    {"files": [{"path": "middleware/cls_<name>.py", "content": "<whole file>"},
               {"path": "middleware/cls_<name>.py", "search": "<exact text>", "replace": "<text>"},
               {"path": "tools/cls_<name>.py", "delete": true}],
     "enable":  {"middlewares": ["cls_<name>"], "tools": ["cls_<name>"]},
     "disable": {"middlewares": ["cls_<name>"], "tools": []}}

Paths are limited to modules the method owns: middleware/cls_*.py, tools/cls_*.py and
tool_descriptions/cls_*.json. Existing runtime files and built-in tools are out of scope.

Nothing in this module executes proposed code. Python files are only parsed.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from dataclasses import dataclass

import yaml

OWN = re.compile(
    r"^(middleware/cls_[a-z0-9_]{1,40}\.py|tools/cls_[a-z0-9_]{1,40}\.py|tool_descriptions/cls_[a-z0-9_]{1,40}\.json)$"
)
NAME = re.compile(r"^cls_[a-z0-9_]{1,40}$")
HOOKS = ("before_llm", "after_llm", "before_tool", "after_tool", "before_final")

INTERFACE = """CODE PATCHES (optional). Besides text you may change harness code, by adding or rewriting
modules of your own. Use code when the mistake is mechanical and a rule in the prompt has not
prevented it or cannot: the form of the final answer, a missing check before answering, giving up
or stopping too early, a tool result that needs trimming or a hint. One small module per idea.
Module names must be cls_<name> with 1-40 lowercase letters, digits or underscores after cls_.

A middleware is a Python file middleware/cls_<name>.py that defines any of these coroutines:
  async def before_llm(messages, ctx)            -> the message list (you may append {"role": "user", "content": ...})
  async def after_tool(name, args, result, ctx)  -> None, or {"result": "<text the agent sees instead>"}
  async def before_tool(name, args, ctx)         -> None, or {"action": "skip", "result": "<text>"}
  async def before_final(answer, ctx)            -> None (accept), or {"action": "replace", "answer": "<text>"},
                                                    or {"action": "continue", "feedback": "<what to fix>"}
"continue" sends the feedback to the agent and lets it go on: a retry. The runtime allows it three
times per task and never on the last turn, so decide with a cheap, deterministic test.
ctx gives: ctx.question (the full task text, with any supplied context), ctx.turn, ctx.max_turns,
ctx.remaining_turns, and ctx.state["<your module name>"], a dict that lives for one task.
A tool is tools/cls_<name>.py with `async def call(args, ctx) -> str` plus
tool_descriptions/cls_<name>.json: {"name": "cls_<name>", "description": "...", "parameters": {JSON schema}}.
Standard library only. No network, no files outside the task directory, no subprocesses. A module
that raises is ignored for that call, so a bug costs the fix, not the task: still, keep it simple.
Do not hard-code anything about the example tasks (no task ids, no answers, no entities from them)."""

REMOTE = """THESE TASKS are worked on a separate task machine, through the agent's `shell` tool; they are
graded by checks run on that machine afterwards, whatever the final answer says, and work left
undone when the turns run out is lost. Your modules run beside the agent, not on that machine: they
cannot read or change the task's files themselves. What they can do: see and rewrite what comes back
from the shell (after_tool with name == "shell"; the result is JSON text with exit_code, output,
timed_out, truncated), refuse or answer a shell call (before_tool; args["command"] is the command),
tell the agent something before a model call (before_llm, e.g. how many turns are left and what must
be done by now; ctx.turn, ctx.max_turns, ctx.remaining_turns), and hold back a final answer once
(before_final "continue"), e.g. when no command of the run changed a file. ctx.state["<module>"] is
where a module remembers what it has seen during the task."""

FORMAT = """To propose code, add a "code" object to your JSON reply:
"code": {"files": [{"path": "middleware/cls_<name>.py", "content": "<the whole file>"}],
         "enable": {"middlewares": ["cls_<name>"], "tools": []},
         "disable": {"middlewares": [], "tools": []}}
To change a module you wrote earlier, give {"path": ..., "search": "<exact text, occurring once>",
"replace": "<new text>"} or the whole file again. {"path": ..., "delete": true} removes one;
"disable" switches one off. Both "enable" and "disable" must be objects whose "middlewares"
and "tools" values are lists of module names, never bare lists. For example, to disable a
middleware: "disable": {"middlewares": ["cls_answer_guard"], "tools": []}.
Leave "code" out when text is enough."""


class PatchError(ValueError):
    pass


@dataclass(frozen=True)
class Change:
    path: str
    kind: str  # write | replace | delete
    content: str = ""
    search: str = ""
    replace: str = ""


@dataclass(frozen=True)
class Proposal:
    changes: tuple
    enable: dict
    disable: dict

    def __bool__(self):
        return bool(self.changes or any(self.enable.values()) or any(self.disable.values()))


def _names(value, what):
    if value is not None and not isinstance(value, dict):
        raise PatchError(f"code.{what} must be an object with middlewares/tools lists")
    out = []
    for kind in ("middlewares", "tools"):
        names = (value or {}).get(kind, [])
        if not isinstance(names, list):
            raise PatchError(f"code.{what}.{kind} must be a list")
        for name in names:
            if not isinstance(name, str) or not NAME.fullmatch(name):
                raise PatchError(f"{what}: not a module of yours: {name!r}")
            out.append((kind, name))
    return {
        kind: tuple(dict.fromkeys(n for k, n in out if k == kind))
        for kind in ("middlewares", "tools")
    }


def parse(reply: dict, *, max_files: int, max_chars: int) -> Proposal:
    """The "code" object of a reply as a validated proposal. An absent object is an empty proposal."""
    code = reply.get("code")
    if code in (None, {}, []):
        return Proposal((), {"middlewares": (), "tools": ()}, {"middlewares": (), "tools": ()})
    if not isinstance(code, dict):
        raise PatchError("code must be an object")
    items = code.get("files") or []
    if not isinstance(items, list) or len(items) > max_files:
        raise PatchError(f"code.files must be a list of at most {max_files} entries")
    changes, seen = [], set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise PatchError("each file needs a path")
        path = item["path"].strip()
        if not OWN.match(path):
            raise PatchError(f"path not allowed: {path}")
        if path in seen:
            raise PatchError(f"two changes to one file: {path}")
        seen.add(path)
        if item.get("delete") is True:
            changes.append(Change(path, "delete"))
        elif isinstance(item.get("content"), str):
            if len(item["content"]) > max_chars:
                raise PatchError(f"{path} is longer than {max_chars} characters")
            changes.append(Change(path, "write", content=item["content"]))
        elif (
            isinstance(item.get("search"), str)
            and isinstance(item.get("replace"), str)
            and item["search"]
        ):
            changes.append(Change(path, "replace", search=item["search"], replace=item["replace"]))
        else:
            raise PatchError(f"{path}: give content, or search and replace, or delete")
    return Proposal(
        tuple(changes), _names(code.get("enable"), "enable"), _names(code.get("disable"), "disable")
    )


def _check(path: str, text: str, max_chars: int) -> None:
    if len(text) > max_chars:
        raise PatchError(f"{path} is longer than {max_chars} characters")
    if "\x00" in text:
        raise PatchError(f"{path} contains a NUL byte")
    if path.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError as error:
            raise PatchError(f"{path} does not parse: line {error.lineno}: {error.msg}") from error
        defined = {node.name for node in tree.body if isinstance(node, ast.AsyncFunctionDef)}
        plain = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        wanted = HOOKS if path.startswith("middleware/") else ("call",)
        if not defined & set(wanted):
            hint = " (it must be `async def`)" if plain & set(wanted) else ""
            raise PatchError(f"{path} defines none of: {', '.join(wanted)}{hint}")
    else:
        try:
            description = json.loads(text)
        except json.JSONDecodeError as error:
            raise PatchError(f"{path} is not JSON: {error.msg}") from error
        stem = path.rsplit("/", 1)[-1].removesuffix(".json")
        if (
            not isinstance(description, dict)
            or description.get("name") != stem
            or not isinstance(description.get("parameters"), dict)
        ):
            raise PatchError(f"{path} needs name {stem!r} and a parameters schema")


def apply(files: dict, proposal: Proposal, *, max_chars: int, max_modules: int):
    """The harness files after a proposal. Returns (writes, deletes); raises PatchError.

    `files` maps path to text for every text file of the parent harness; it is not modified.
    agent.yaml is rewritten here, from the parent's, so that it lists exactly the modules that
    exist and are enabled.
    """
    after = dict(files)
    for change in proposal.changes:
        if change.kind == "delete":
            if change.path not in after:
                raise PatchError(f"cannot delete a file that does not exist: {change.path}")
            del after[change.path]
            continue
        if change.kind == "replace":
            if change.path not in after:
                raise PatchError(f"cannot edit a file that does not exist: {change.path}")
            count = after[change.path].count(change.search)
            if count != 1:
                raise PatchError(
                    f"{change.path}: the search text occurs {count} times, it must occur once"
                )
            text = after[change.path].replace(change.search, change.replace)
        else:
            text = change.content
        _check(change.path, text, max_chars)
        after[change.path] = text if text.endswith("\n") else text + "\n"

    config = yaml.safe_load(after["agent.yaml"]) or {}
    listed = {
        "middlewares": list(config.get("middlewares") or []),
        "tools": list(config.get("tools") or []),
    }
    for kind in ("middlewares", "tools"):
        folder = "middleware" if kind == "middlewares" else "tools"
        for name in proposal.disable[kind]:
            if name in listed[kind]:
                listed[kind].remove(name)
        for name in proposal.enable[kind]:
            if f"{folder}/{name}.py" not in after:
                raise PatchError(f"cannot enable {name}: {folder}/{name}.py does not exist")
            if name not in listed[kind]:
                listed[kind].append(name)
        # A module whose file is gone cannot stay listed.
        listed[kind] = [
            name
            for name in listed[kind]
            if not NAME.fullmatch(name) or f"{folder}/{name}.py" in after
        ]
    for name in listed["tools"]:
        if NAME.fullmatch(name) and f"tool_descriptions/{name}.json" not in after:
            raise PatchError(f"Missing description for enabled tool {name}")
    own = [name for kind in listed for name in listed[kind] if NAME.match(name)]
    if len(own) > max_modules:
        raise PatchError(f"more than {max_modules} modules enabled")
    config["middlewares"], config["tools"] = listed["middlewares"], listed["tools"]
    rendered = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    if yaml.safe_load(after["agent.yaml"]) != config:
        after["agent.yaml"] = rendered
    writes = {path: text for path, text in after.items() if files.get(path) != text}
    deletes = [path for path in files if path not in after]
    return writes, deletes


def diff(files: dict, writes: dict, deletes: list) -> str:
    """Unified diff of a change against the parent harness, in the form `git apply` reads."""
    out = []
    for path in sorted({*writes, *deletes}):
        before = files.get(path)
        after = None if path in deletes else writes[path]
        old = [] if before is None else before.splitlines(keepends=True)
        new = [] if after is None else after.splitlines(keepends=True)
        body = list(
            difflib.unified_diff(
                old,
                new,
                "/dev/null" if before is None else f"a/{path}",
                "/dev/null" if after is None else f"b/{path}",
            )
        )
        if not body:
            continue
        out.append(f"diff --git a/{path} b/{path}\n")
        if before is None:
            out.append("new file mode 100644\n")
        if after is None:
            out.append("deleted file mode 100644\n")
        out.extend(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in body
        )
    return "".join(out)


def owned(files: dict) -> dict:
    """The method's own modules in a harness, path to text."""
    return {path: text for path, text in sorted(files.items()) if OWN.match(path)}


def enabled(files: dict) -> dict:
    config = yaml.safe_load(files.get("agent.yaml", "")) or {}
    return {
        kind: [name for name in config.get(kind) or [] if NAME.match(str(name))]
        for kind in ("middlewares", "tools")
    }
