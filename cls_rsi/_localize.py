"""Where inside an attempt it went wrong: step-level, read off the record.

`_stages.diagnose` names the kind of failure (out of turns, wrong pick, ...). This module adds
where in the trajectory it happened, so that the Worker can aim a change at a step rather than at
a task: the tool call whose result first held the reference, the first failing command, calls
that repeated an earlier one, the checks that failed. No model call; the same record always
gives the same localization.

    localize(item) -> {"stage", "turns", "limit", "tool_calls", "repeated_calls", "failed_calls",
                       "first_failure", "evidence", "failed_checks", "where"}

"where" is one plain sentence for the Worker; the other fields are for tallies.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from . import _stages as stages

_CHECK = re.compile(r"^(FAILED|ERROR)\s+(\S+)", re.MULTILINE)


def _calls(item):
    """[(name, args text, result text)] for every tool call of the attempt, in order."""
    pending, out = {}, []
    for message in item.messages or ():
        if not isinstance(message, Mapping):
            continue
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or ():
                if not isinstance(call, Mapping):
                    continue
                function = (
                    call.get("function") if isinstance(call.get("function"), Mapping) else call
                )
                name = str(function.get("name") or "")
                args = function.get("arguments")
                args = (
                    args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
                )
                out.append([name, args, None])
                if call.get("id"):
                    pending[call["id"]] = len(out) - 1
        elif message.get("role") == "tool":
            content = message.get("content")
            text = content if isinstance(content, str) else json.dumps(content, default=str)
            index = pending.pop(message.get("tool_call_id"), None)
            if index is None:
                index = next((i for i, call in enumerate(out) if call[2] is None), None)
            if index is not None:
                out[index][2] = text
    return [(name, args, result or "") for name, args, result in out]


def _failed(result: str):
    """A short reason when a tool result reports a failure, else None."""
    try:
        value = json.loads(result)
    except (json.JSONDecodeError, TypeError):
        value = None
    if isinstance(value, Mapping):
        if value.get("timed_out"):
            return "timed out"
        code = value.get("exit_code")
        if isinstance(code, int) and code != 0:
            tail = " ".join(str(value.get("output") or "").split())[-160:]
            return f"exit {code}: {tail}"
        if value.get("error"):
            return " ".join(str(value["error"]).split())[:160]
    if re.match(r"\s*(error|traceback)\b", result, re.IGNORECASE):
        return " ".join(result.split())[:160]
    return None


def localize(item) -> dict:
    found = stages.diagnose(item)
    used, limit = stages._turns(item)
    calls = _calls(item)
    seen, repeated, failed, first = set(), 0, 0, None
    for index, (name, args, result) in enumerate(calls, start=1):
        key = (name, args)
        repeated += key in seen
        seen.add(key)
        reason = _failed(result)
        if reason:
            failed += 1
            if first is None:
                first = {"call": index, "tool": name, "reason": reason}
    refs = stages.references(item.task.ground_truth)
    evidence = None
    if refs:
        question = stages.normal(item.task.question)
        if any(ref in question for ref in refs):
            evidence = {"in": "task input"}
        else:
            for index, (name, _, result) in enumerate(calls, start=1):
                if any(ref in stages.normal(result) for ref in refs):
                    evidence = {"in": "tool result", "call": index, "tool": name}
                    break
    checks = []
    last = item.messages[-1] if item.messages else {}
    if isinstance(last, Mapping) and isinstance(last.get("checks"), str):
        checks = [name.rsplit("::", 1)[-1] for _, name in _CHECK.findall(last["checks"])][:6]
    stage = found["stage"]
    parts = []
    if stage == "out_of_turns":
        parts.append(f"it used all {used} turns" + (f" of {limit}" if limit else ""))
    elif stage == "run_failed":
        parts.append("the run did not finish")
    elif stage == "no_answer":
        parts.append("it ended with an empty answer")
    if evidence and evidence["in"] == "task input":
        parts.append(
            "the reference answer was in the task input"
            + (
                "; the answer contains it but with the wrong extent or form"
                if stage == "answer_form"
                else "; the agent picked something else"
                if stage == "wrong_pick"
                else ""
            )
        )
    elif evidence:
        parts.append(
            f"the reference first appeared in the result of tool call {evidence['call']} "
            f"({evidence['tool']}) and the agent then answered something else"
        )
    elif refs and stage in ("wrong_pick", "no_evidence"):
        parts.append(
            "the reference never appeared in anything the agent read"
            + (f" ({len(calls)} tool calls)" if calls else ", and it made no tool call")
        )
    elif stage == "answer_form":
        parts.append("the answer overlaps the reference but has the wrong extent or form")
    if repeated:
        parts.append(f"{repeated} of {len(calls)} tool calls repeated an earlier call exactly")
    if first:
        parts.append(
            f"{failed} tool calls failed, first at call {first['call']} ({first['tool']}: {first['reason'][:120]})"
        )
    if checks:
        parts.append("failed checks: " + ", ".join(checks))
    elif stage == "checks_failed":
        parts.append("the agent stopped by itself and the task's checks did not pass")
    if stage == "no_change":
        parts.append("no command changed a file of the task")
    if found["cut_output"]:
        parts.append("a tool result was truncated")
    return {
        "stage": stage,
        "turns": used,
        "limit": limit,
        "tool_calls": len(calls),
        "repeated_calls": repeated,
        "failed_calls": failed,
        "first_failure": first,
        "evidence": evidence,
        "failed_checks": checks,
        "cut_output": found["cut_output"],
        "where": "; ".join(parts) or stage,
    }


def tally(found) -> dict:
    """Counts over many localizations: stages, and the step-level patterns behind them."""
    found = list(found)
    out = {"attempts": len(found), "stages": stages.tally(found)}
    patterns = {
        "evidence_read_then_dropped": sum(
            1 for f in found if (f["evidence"] or {}).get("in") == "tool result"
        ),
        "evidence_in_task_input": sum(
            1 for f in found if (f["evidence"] or {}).get("in") == "task input"
        ),
        "repeated_tool_calls": sum(1 for f in found if f["repeated_calls"]),
        "failed_tool_calls": sum(1 for f in found if f["failed_calls"]),
        "no_tool_call": sum(1 for f in found if not f["tool_calls"]),
        "truncated_tool_result": sum(1 for f in found if f["cut_output"]),
    }
    out["patterns"] = {key: value for key, value in patterns.items() if value}
    return out
