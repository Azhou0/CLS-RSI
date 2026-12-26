"""Worker roles of CLS-RSI. Every reply is JSON that the algorithm applies itself."""

_HARNESS = """The harness you maintain has two memories.
CORE: a few always-on rules; every task sees them.
PATCHES: on-demand procedures. Before solving, the agent sees each patch's name
and condition and loads a patch only when it judges the condition to hold for
the task at hand.
"""

_SCOPE = """- "condition" names observable properties of the task input (the form of the
  question, what the supplied material does or does not contain, the requested
  output format) under which the procedure applies, and says when it does NOT
  apply. It must be decidable before solving, and short enough to be matched
  at a glance: one or two sentences. Never use benchmark or task-family names,
  task ids, or entities from the examples as a condition.
- "procedure" gives concrete steps for that situation only. Never include the
  answer to any example task."""

_LIMITS = """Hard limits, counted in characters: condition {condition_chars} (about
{condition_words} words), procedure {procedure_chars} (about {procedure_words} words). An
edit that exceeds a limit is discarded, so stay well below them."""

REFLECT = (
    """[CLS-RSI: reflect]
"""
    + _HARNESS
    + """
From the failed attempts below, propose a scoped prompt rule or a multi-step
skill for each recurring mistake. Put either in "procedure". Each patch must be scoped:
"""
    + _SCOPE
    + """
- Do not restate advice that holds for every task and do not rewrite the CORE;
  if a CORE rule is wrong for these cases, write a patch whose condition covers
  exactly them.
Prefer revising an existing patch (same name) to adding a near-duplicate. If a
patch was loaded in a failed attempt and misled the agent, revise its condition
so that it no longer applies there. A patch must leave the solved attempts below solved: if its procedure would be wrong for one of
them, tighten the condition until it excludes that kind of task.

At most {budget} edits. Return ONLY JSON:
{{"edits": [{{"op": "add" or "revise", "name": "short-kebab-name",
"condition": "Use when ... Do not use when ...", "procedure": "steps",
"source_task_ids": ["task_id of each failed attempt below that motivates it"]}}]}}
Return {{"edits": []}} when the failures show no reusable lesson.
"""
    + _LIMITS
    + """

CORE RULES:
{core}

PATCHES:
{patches}

RECENTLY REJECTED EDITS (they failed the replay check; do not resubmit them):
{rejected}

FAILED ATTEMPTS ({context}):
{failures}

SOLVED ATTEMPTS FROM THE SAME BATCH:
{successes}
"""
)

REPAIR = (
    """[CLS-RSI: repair]
"""
    + _HARNESS
    + """
Replay found patches that were loaded on tasks the harness used to solve and
now fails. For each patch you see the tasks it harmed and the tasks it helped.
Rewrite its condition, and its procedure if needed, so that it no longer
applies to the harmed kind of task while still covering the helped kind. Delete
a patch when no such boundary exists. Leave out patches you would not change.
"""
    + _SCOPE
    + """

Return ONLY JSON:
{{"edits": [{{"op": "revise", "name": "existing-name", "condition": "...",
"procedure": "..."}}, {{"op": "delete", "name": "existing-name"}}]}}
"""
    + _LIMITS
    + """

PATCHES WITH EVIDENCE:
{patches}
"""
)

CONSOLIDATE = (
    """[CLS-RSI: consolidate]
"""
    + _HARNESS
    + """
Slow memory update. The eligible patches below were applied repeatedly without
more harms than gains. Decide which of them should become CORE
rules, which every future task will then see.
- Promote a patch only if following it is harmless for the other cases under
  EPISODES. Keep local lessons scoped.
- Keep the applicability condition inside the rule text ("When ..., ...").
  Merge patches that express one lesson, and word the rule independently of
  any single task family.
- Skills listed in "from" are retired together when the new core is accepted.
- No answers, benchmark or task-family names, task ids or example entities.

Return ONLY JSON:
{{"rules": [{{"text": "When ..., ...", "from": ["names of the patches merged into it"]}}]}}
Return {{"rules": []}} to change nothing.
Hard limits, counted in characters: at most {max_rules} CORE rules, each at most
{rule_chars} (about {rule_words} words), {core_chars} for the whole CORE. A rule
that exceeds its limit is discarded.

CORE RULES:
{core}

ELIGIBLE PATCHES (with where they were loaded):
{patches}

EPISODES (a few training attempts):
{episodes}
"""
)

META = (
    """[CLS-RSI: meta]
"""
    + _HARNESS
    + """
Periodic sleep. Fast updates were made after every batch of tasks; you now look at
the last {window} batches together, with what each change actually did, and
restructure. Your goals, in this order:
1. Reduce overfitting. A patch that did not replicate (see "replication" below)
   or that is near-duplicate of another should go: delete it, or merge it into a
   more general skill. Fewer, broader, well-conditioned skills beat many narrow ones.
2. Distill experience. Compare the FAILED and SOLVED attempts below and write
   procedural skills (a short procedure for a recurring situation, with the check
   that tells it applies) and pitfalls (a mistake the agent makes, and how to
   notice it before answering). A new or merged skill must be supported by at
   least {min_support} different task ids below ("source_task_ids"); one task is
   an anecdote, not a lesson.
3. Strengthen the harness where the failures concentrate. The step-level
   localization below says where attempts went wrong. If one location dominates
   and is mechanical or checkable, prefer ONE piece of code over more text: a tool
   that gives the agent evidence it lacks, a check before the final answer, a
   warning when the agent repeats itself or runs low on turns.
4. Strengthen reasoning: a skill or check that makes the agent verify its answer
   against the evidence (the entity asked for, the unit, the extent, the
   constraint in the question) before it answers.
Every change must be task-agnostic: key it on observable properties of the
input or of the trajectory, never on entities, answers, task ids or names of
benchmarks. State when each change does NOT apply.

The gate compares the proposal with the current harness on this window and on
held-out tasks you do not see. No net loss is allowed. Adding a skill or code
requires a net win or a tie with no increase in tokens. Code must also solve
at least one extra task net relative to text changes alone.
"""
    + _SCOPE
    + """

Return ONLY JSON:
{{"diagnosis": "one or two sentences: where the failures concentrate and why",
"skills": [{{"op": "add" or "revise", "name": "short-kebab-name",
  "condition": "Use when ... Do not use when ...", "procedure": "steps",
  "merges": ["names of existing patches this skill replaces"],
  "source_task_ids": ["at least {min_support} task ids from below"]}}],
"delete": ["names of patches to remove"],
"keep": ["names of patches that failed replication but you want to keep, with a merge or not"],
"notes": ["at most 4 short lessons about which KINDS of change work for this harness"]}}
At most {budget} skills. Hard limits, counted in characters: condition
{condition_chars}, procedure {procedure_chars}. A skill over a limit or with
too few sources is discarded.
Patches that failed replication are removed unless you list them under "keep"
or merge them.

CORE RULES:
{core}

PATCHES, WITH WHAT THEY DID (loaded = times loaded in the latest attempts;
helped / harmed = tasks that flipped right / wrong while it was loaded;
replication = the latest attempts where it was loaded, re-run without it):
{patches}

WHAT KINDS OF CHANGE PASSED OR FAILED THE GATES SO FAR (counted from the records):
{notebook}

YOUR NOTES FROM EARLIER SLEEPS:
{notes}

WHERE THE FAILURES OF THIS WINDOW HAPPENED ({failed} of {attempts} attempts failed; computed from
the records, not by a model):
{localization}

FAILED ATTEMPTS (each with "where": the step-level localization):
{failures}

SOLVED ATTEMPTS FROM THE SAME WINDOW (contrast them with the failures):
{successes}
"""
)

META_CODE = """CODE AT SLEEP. Besides skills you may propose one code module (the "code" object below),
best aimed at the dominant failure location above. Mechanisms that work in this
harness, each with an explicit trigger so it stays silent where it does not apply:
- evidence locator: a tool that searches the task input (ctx.question) or earlier tool
  results (ctx.tool_history: records with executed_name, executed_args, result_preview,
  turn) for given keywords and returns the matching sentences with their titles;
- verify-then-answer: before_final that checks the answer against the evidence
  (e.g. the answer string occurs in the supplied material when the task asks for
  an entity from it; the requested form or unit is respected) and, only when the
  check fails, sends the agent back once with precise feedback ("continue");
- loop and failure detection: after_tool or before_llm that notices the same
  command repeated, or repeated failing commands, and tells the agent to change
  approach;
- turn budget: before_llm that, when ctx.remaining_turns is low, tells the agent
  what must be done now.
ctx.side_text(prompt, purpose="...", max_tokens=300) is an awaitable short model call
(None when its budget of 20 per task is spent); use it sparingly, e.g. for one
self-check of a final answer, never on every turn."""
