"""Where an attempt failed: one stage per failed attempt, read off its record.

No model call. The stage tells the Worker what kind of change can help: a mechanical failure
(the run broke, the turns ran out, nothing was answered, the right thing was answered in the
wrong form, a tool result was cut) is something harness code can catch; picking the wrong
entity or having no evidence is not, or not directly.

Stages, first match wins:
  run_failed      the attempt did not finish (error, timeout)
  out_of_turns    the agent used every turn it had
  no_answer       it finished with an empty answer
  answer_form     the answer has evidence of an output form or extent problem
  uncertain_overlap  a similar QA answer may name a different entity or relation
  wrong_pick      the reference occurs in the question, its context or a tool result, and the
                  answer is something else
  no_evidence     the reference occurs nowhere the agent could read
`cut_output` is a flag next to the stage: some tool result of the attempt was truncated.
"""

from __future__ import annotations

import difflib
import json
import re
import string
from collections.abc import Mapping

MECHANICAL = ("run_failed", "out_of_turns", "no_answer", "no_change", "answer_form")
ORDER = (*MECHANICAL, "uncertain_overlap", "wrong_pick", "no_evidence", "checks_failed")
MEANING = {
    "run_failed": "the attempt did not finish (error or timeout)",
    "out_of_turns": "the agent used every turn it had",
    "no_answer": "it finished with an empty answer",
    "answer_form": "the answer overlaps the reference: right content, wrong extent or format",
    "uncertain_overlap": "the response and the reference look similar; their identity and the required extent are unresolved",
    "wrong_pick": "the reference was in the question, its context or a tool result; the agent answered something else",
    "no_evidence": "the reference was nowhere the agent could read",
    "no_change": "the agent ended without changing any file of the task",
    "checks_failed": "the agent did its work and stopped by itself; the task's checks did not pass",
}
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({mark: " " for mark in string.punctuation + "–—‘’“”"})


def normal(text) -> str:
    text = _ARTICLES.sub(" ", str(text or "").lower().translate(_PUNCT))
    return " ".join(text.split())


def references(truth) -> list:
    if truth is None:
        return []
    items = truth if isinstance(truth, (list, tuple, set)) else [truth]
    return [text for text in (normal(item) for item in items) if text]


def _turns(item):
    """(turns used, turn limit or None)."""
    usage = item.usage if isinstance(item.usage, Mapping) else {}
    calls = [call for call in usage.get("model_calls") or () if isinstance(call, Mapping)]
    used = max(
        [call.get("turn") or 0 for call in calls if isinstance(call.get("turn"), int)] or [0]
    )
    if not used:
        used = sum(
            1
            for message in item.messages or ()
            if isinstance(message, Mapping) and message.get("role") == "assistant"
        )
    limit = None
    for message in item.messages or ():
        if isinstance(message, Mapping) and message.get("type") == "RunConfig":
            value = (message.get("config") or {}).get("max_turns")
            limit = value if isinstance(value, int) and value > 0 else None
            break
    return used, limit


def _tool_text(item):
    parts, cut = [], False
    for message in item.messages or ():
        if not isinstance(message, Mapping) or message.get("role") != "tool":
            continue
        content = message.get("content")
        text = (
            content
            if isinstance(content, str)
            else json.dumps(content, ensure_ascii=False, default=str)
        )
        parts.append(text)
        cut = cut or bool(re.search(r'"truncated"\s*:\s*true', text))
    return " ".join(parts), cut


def _has_suffix(item):
    parts = re.split(r"\s+—\s+|\s+–\s+|\s+-\s+|\s*\(|,\s+|\.\s+|\n", item.output or "", maxsplit=1)
    return (
        len(parts) == 2
        and bool(parts[1].strip())
        and normal(parts[0]) in references(item.task.ground_truth)
    )


def diagnose(item) -> dict:
    """{"stage", "cut_output", "turns"} for a failed attempt."""
    used, limit = _turns(item)
    tools, cut = _tool_text(item)
    answer = normal(item.output)
    refs = references(item.task.ground_truth)
    if not refs:
        # A task graded by checks, not by a reference answer (coding tasks). The attempt is
        # graded however it stopped, so the turn limit is looked at first.
        last = item.messages[-1] if item.messages else {}
        if limit and used >= limit:
            stage = "out_of_turns"
        elif item.status != "finished":
            stage = "run_failed"
        elif isinstance(last, Mapping) and last.get("changed") is False:
            stage = "no_change"
        else:
            stage = "checks_failed"
    elif item.status != "finished":
        stage = "run_failed"
    elif limit and used >= limit:
        stage = "out_of_turns"
    elif not answer:
        stage = "no_answer"
    else:
        words = set(answer.split())
        overlap = any(
            ref in answer
            or answer in ref
            or (
                len(words & set(ref.split())) * 2 >= len(set(ref.split()))
                and words & set(ref.split())
            )
            or difflib.SequenceMatcher(None, ref, answer).ratio() >= 0.8
            for ref in refs
        )
        if overlap:
            if "exact_match" in (item.metrics or {}) and not _has_suffix(item):
                stage = "uncertain_overlap"
            else:
                stage = "answer_form"
        else:
            readable = normal(item.task.question) + " " + normal(tools)
            stage = "wrong_pick" if any(ref in readable for ref in refs) else "no_evidence"
    return {"stage": stage, "cut_output": cut, "turns": used}


def tally(found) -> dict:
    counts = {}
    for entry in found:
        counts[entry["stage"]] = counts.get(entry["stage"], 0) + 1
    out = {stage: counts[stage] for stage in ORDER if stage in counts}
    cut = sum(1 for entry in found if entry["cut_output"])
    if cut:
        out["cut_output"] = cut
    return out


def mechanical(counts) -> int:
    return sum(counts.get(stage, 0) for stage in MECHANICAL) + counts.get("cut_output", 0)


def brief(counts, demand: bool) -> str:
    """The block of the reflection prompt that reports the stages."""
    lines = [
        'WHERE THE FAILURES SHOWN ABOVE HAPPENED (each failure carries its "stage"; computed from the records, not by a model):'
    ]
    for stage, count in counts.items():
        meaning = MEANING.get(
            stage, "some tool result of the attempt was truncated before the agent read it"
        )
        lines.append(f"  {stage}: {count}  ({meaning})")
    top = max(
        (stage for stage in counts if stage in MECHANICAL or stage == "cut_output"),
        key=lambda s: counts[s],
        default=None,
    )
    if demand and top:
        lines.append(
            f'{mechanical(counts)} of these are mechanical. Your reply MUST contain a "code" object aimed at the most frequent '
            f"mechanical stage ({top}): code that catches the mistake when it happens (check or repair the final answer, send the "
            "agent back once with precise feedback, warn before the turns run out, shorten or re-read a cut tool result). You may add "
            "text edits too. The two are tested separately on the same tasks: the code is kept only if tasks pass with it that do "
            "not pass with your text edits alone, so do not write code that merely repeats a rule."
        )
    elif top is None:
        lines.append(
            "None of these is mechanical: code is unlikely to help here, unless a new tool would give the agent evidence it lacks."
        )
    return "\n".join(lines)
