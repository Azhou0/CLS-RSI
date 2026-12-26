"""CLS-RSI, single-source Wake and Sleep for FlashRSI MiniAgent."""

import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from flashrsi.core import Algorithm, Results

from . import _localize, _patch, _prompts, _stages
from ._gates import code_passes, compare, passes
from ._memory import (
    Credit,
    Patch,
    ProposalError,
    loaded,
    next_rule_id,
    parse_json,
    read_core,
    read_patches,
    skill_path,
    slug,
    text_field,
    write_core,
)


def _dump(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def _clip(text, limit):
    # Supplied-context QA places the actual question last.
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return text[:head] + "\n...[clipped]...\n" + text[head - limit :]


def _names(values):
    if not isinstance(values, list):
        raise ProposalError("Expected a list of skill names")
    return {slug(v) for v in values}


class CLSRSI(Algorithm):
    name = "cls_rsi"
    description = "Learn scoped skills during Wake and consolidate them during Sleep."
    evolve_scope = observation_scope = {"skill", "prompt", "tool", "code", "config"}
    _defaults = {"seed": 42, "batch_size": 4, "max_evidence_chars": 60000}
    _ranges = {"seed": int, "batch_size": (int, 1)}
    _limits = dict(
        condition_chars=450, condition_words=50, procedure_chars=1500, procedure_words=166
    )

    def _check(self):
        self.core_path = self._instruction_path()
        self.metric = self.benchmark.primary_metric
        train, dev = self.benchmark.train, self.benchmark.dev
        if not train or not dev:
            raise ValueError("CLS-RSI needs nonempty train and dev splits")
        self.ids = {t.task_id: f"train-{i}" for i, t in enumerate(train)}
        if len({t.task_id for t in (*train, *dev)}) != len(train) + len(dev):
            raise ValueError("Duplicate train/dev task ID")

    async def evolve(self):
        self.rng = random.Random(self.config.seed)
        self.latest = {}  # Last accepted attempts, never candidate-only results.
        self.credit = defaultdict(Credit)
        self.fresh = set()
        self.rejected = []
        self.notes = []
        self.book = defaultdict(lambda: {"proposed": 0, "kept": 0, "gain": 0})
        batch_size = self.config.batch_size
        train = self.benchmark.train
        window = []
        self._save_snapshot(self.target.snapshot)
        for self.step, start in enumerate(range(0, len(train), batch_size), 1):
            batch = train[start : start + batch_size]
            attempts = await self._evaluate(self.target.snapshot, batch, label="wake")
            self._remember(attempts)
            window.extend(attempts)
            await self._wake(attempts)
            if self.step % 3 == 0 or start + batch_size >= len(train):
                await self._sleep(window)
                self.fresh.clear()
                window = []
        await self._finish()
        self._record("checkpoint", {"snapshot_id": self.target.snapshot.id, "steps": self.step})
        return self.target.snapshot

    def _sample(self, pool, n):
        return (
            [pool[i] for i in sorted(self.rng.sample(range(len(pool)), n))]
            if len(pool) > n
            else list(pool)
        )

    def _skills(self):
        return read_patches(self._read_text(self.target.snapshot), "skills")

    def _remember(self, results, edited=()):
        for name in edited:
            self.credit.pop(name, None)
        skills = self._skills()
        for t in results:
            key = t.task.task_id
            previous = self.latest.pop(key, None)
            self.latest[key] = t
            for name in loaded(t, skills):
                c = self.credit[name]
                c.tasks[key] = bool(t.metrics[self.metric])
                if previous is None:
                    continue
                delta = t.metrics[self.metric] - previous.metrics[self.metric]
                if delta > 0:
                    c.helped.add(key)
                    c.harmed.discard(key)
                elif delta < 0:
                    c.harmed.add(key)
                    c.helped.discard(key)

    def _row(self, t):
        # All Worker examples pass through the train-only ID map.
        row = dict(
            task_id=self.ids[t.task.task_id],
            question=_clip(t.task.question, 6000),
            answer=_clip(t.output, 600),
            reference=t.task.ground_truth,
            score=t.metrics[self.metric],
            loaded_patches=loaded(t, self._skills()),
        )
        if not row["score"]:
            loc = _localize.localize(t)
            row.update(stage=loc["stage"], where=loc["where"])
            row["steps"] = [
                _clip(_dump(m), 600)
                for m in self._trajectory_evidence(t)["messages"]
                if m.get("role") not in ("system", "developer", "user")
            ][-8:]
        else:
            row["question"] = _clip(t.task.question, 900)
        return row

    def _examples(self, keys):
        return [self._row(self.latest[k]) for k in sorted(keys) if k in self.ids][:6]

    def _decision(self, phase, **record):
        self._record(
            "decision",
            dict(kind=phase, step=self.step, snapshot_id=self.target.snapshot.id, **record),
        )

    async def _ask(self, phase, prompt):
        try:
            return parse_json(await self.worker.ask(prompt))
        except (RuntimeError, ProposalError) as error:
            self._decision(phase, accepted=False, reason=str(error))
            return None

    def _with_code(self, prompt, hint):
        files = self._read_text(self.target.snapshot)
        owned = _patch.owned(files)
        modules = "\n\n".join(f"--- {k}\n{v}" for k, v in owned.items())
        remote = _patch.REMOTE if self.benchmark.name == "terminal_bench" else ""
        return "\n\n".join(
            (
                prompt,
                hint,
                _patch.INTERFACE,
                remote,
                _patch.FORMAT,
                "Limits: 3 files per proposal, 6000 characters each, 4 enabled modules.",
                f"YOUR MODULES NOW (enabled: {_dump(_patch.enabled(files))}):\n{modules or '(none yet)'}",
            )
        )

    async def _wake(self, attempts):
        failed = [t for t in attempts if not t.metrics[self.metric]]
        if not failed:
            self._decision("wake", accepted=False, reason="no_failures")
            return
        solved = [t for t in attempts if t.metrics[self.metric]]
        counts = _stages.tally(_stages.diagnose(t) for t in failed)
        prompt = _prompts.REFLECT.format(
            **self._limits,
            budget=3,
            context="current batch",
            core=_dump(read_core(self._read_text(self.target.snapshot)[self.core_path])),
            patches=_dump(
                [
                    dict(name=p.name, condition=p.condition, procedure=p.procedure)
                    for p in self._skills().values()
                ]
            ),
            rejected=_dump(self.rejected[-4:]),
            failures=self._evidence(self._row(t) for t in failed),
            successes=_dump([self._row(t) for t in solved]),
        )
        if self.book:
            prompt += "\nEDIT HISTORY\n" + _dump(self.book)
        if self.notes:
            prompt += "\nNOTES FROM EARLIER SLEEPS\n" + _dump(self.notes)
        hint = _stages.brief(counts, _stages.mechanical(counts) >= 2)
        value = await self._ask("wake", self._with_code(prompt, hint))
        if value is None:
            return
        # Paper Eq. (Wake) compares against the stored scores of this batch.
        # The published batches (4 or 8) fit the failure and success caps.
        probes = Results(failed[:8] + self._sample(solved, 8), metric=self.metric)
        await self._propose("wake", value, probes, failed)

    async def _replicate(self):
        """Repeat recent training attempts with one skill removed."""
        checks = {}
        for name in [n for n in self._skills() if n in self.fresh][:4]:
            keys = [k for k, t in self.latest.items() if k in self.ids and loaded(t, [name])]
            keys = sorted(reversed(keys), key=lambda k: k not in self.credit[name].helped)[:8]
            if not keys:
                checks[name] = dict(status="too_few_loads", tasks=len(keys))
                continue
            without, _ = self._build([], {name})
            baseline = Results([self.latest[k] for k in keys], metric=self.metric)
            results = await self._evaluate(without, [t.task for t in baseline], label="replication")
            cost = -compare(baseline, results).net
            checks[name] = dict(
                status="replicated" if cost >= 1 else "not_replicated",
                tasks=len(keys),
                loss_on_removal=cost,
            )
        return checks

    async def _sleep(self, window):
        checks = await self._replicate()
        dev = self._sample(self.benchmark.dev, 30)
        tasks = dev + self._sample([t.task for t in window], 16)
        baseline = await self._evaluate(self.target.snapshot, tasks, label="meta_base")
        self._remember(baseline)
        failed = [t for t in window if not t.metrics[self.metric]]
        solved = [t for t in window if t.metrics[self.metric]]
        skills = []
        for name, p in self._skills().items():
            c = self.credit[name]
            skills.append(
                dict(
                    name=name,
                    condition=p.condition,
                    procedure=p.procedure,
                    loaded=len(c.tasks),
                    helped=len(c.helped),
                    harmed=len(c.harmed),
                    replication=checks.get(name),
                )
            )
        prompt = _prompts.META.format(
            **self._limits,
            window=(len(window) + self.config.batch_size - 1) // self.config.batch_size,
            min_support=3,
            budget=4,
            core=_dump(read_core(self._read_text(self.target.snapshot)[self.core_path])),
            patches=_dump(skills),
            notebook=_dump(self.book),
            notes=_dump(self.notes),
            failed=len(failed),
            attempts=len(window),
            localization=_dump(_localize.tally(_localize.localize(t) for t in failed)),
            failures=self._evidence(self._row(t) for t in failed[:12]),
            successes=_dump([self._row(t) for t in self._sample(solved, 6)]),
        )
        value = await self._ask("sleep", self._with_code(prompt, _prompts.META_CODE))
        value = value or {}
        notes = value.get("notes")
        if isinstance(notes, list):
            self.notes = [v[:300] for v in notes if isinstance(v, str)][:4] or self.notes
        prune = {k for k, v in checks.items() if v["status"] == "not_replicated"}
        try:
            prune -= _names(value.get("keep", []))
        except ProposalError:
            pass
        self._record("replication_summary", dict(step=self.step, skills=checks))
        accepted = await self._propose("sleep", value, baseline, window, prune)
        if (
            prune
            and not accepted
            and (value.get("skills") or value.get("code") or value.get("delete"))
        ):
            await self._propose("audit", {}, baseline, window, prune)

    def _build(self, upserts, removals, core=None):
        """Apply edits atomically, displacing the oldest weakly supported skills first."""
        parent = self.target.snapshot
        if not upserts and not removals and core is None:
            return parent, set()
        files = self._read_text(parent)
        skills = self._skills()
        kept = {k: v for k, v in skills.items() if k not in removals}
        new = {p.name: p for p in upserts}
        idle = sorted(
            kept.keys() - new.keys(),
            key=lambda k: (self.credit[k].support(kept[k].sources), kept[k].step, k),
        )
        kept.update(new)
        while len(kept) > 24 or sum(len(p.condition) for p in kept.values()) > 4000:
            if not idle:
                raise ProposalError("Skill catalog budget exceeded")
            del kept[idle.pop(0)]
        if core is None:
            core = read_core(files[self.core_path])
        writes = {skill_path("skills", k): p.render() for k, p in new.items()}
        writes[self.core_path] = write_core(files[self.core_path], core, cue=bool(kept))
        removed = skills.keys() - kept.keys()
        deletes = [skill_path("skills", k) for k in removed]
        return self._materialize(parent, writes, deletes), removed | new.keys()

    def _materialize(self, parent, writes, deletes):
        if not deletes:
            return self._candidate(parent, writes)
        working = self._run_dir / "working" if self._run_dir else None
        with parent.check_out(working_dir=working) as directory:
            for name, contents in writes.items():
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")
            for name in deletes:
                (directory / name).unlink()
            return self._commit(parent, directory)

    def _text(self, phase, value, examples, prune):
        known = self._skills()
        evidence = {self.ids[t.task.task_id]: t.task.task_id for t in examples}
        edits = value.get("skills" if phase == "sleep" else "edits", [])
        if not isinstance(edits, list):
            raise ProposalError("Edits must be a list")
        remove = set(prune)
        if phase == "sleep":
            remove |= _names(value.get("delete", [])) & known.keys()
        new = {}
        skipped = []
        for edit in edits[: 4 if phase == "sleep" else 3]:
            try:
                if not isinstance(edit, dict):
                    raise ProposalError("Invalid edit")
                name = slug(edit.get("name"))
                old = known.get(name)
                if phase == "repair":
                    if not old or name not in self.suspects:
                        raise ProposalError("Unknown skill under repair")
                    if edit.get("op") == "delete":
                        remove.add(name)
                        continue
                if edit.get("op") not in ("add", "revise") or name in new:
                    raise ProposalError("Invalid or duplicate skill")
                refs = edit.get("source_task_ids", [])
                if not isinstance(refs, list):
                    raise ProposalError("Invalid source_task_ids")
                sources = {evidence[k] for k in refs if isinstance(k, str) and k in evidence}
                if phase == "sleep" and len(sources) < 3:
                    raise ProposalError("A distilled skill needs three training examples")
                if not sources and phase == "wake":
                    sources.update(evidence.values())
                if old:
                    sources.update(old.sources)
                skill = Patch(
                    name,
                    text_field(edit, "condition", 450),
                    text_field(edit, "procedure", 1500),
                    self.benchmark.name,
                    old.step if old else self.step,
                    tuple(sorted(sources)),
                )
                if phase == "sleep":
                    remove |= _names(edit.get("merges", [])) & known.keys()
                new[name] = skill
            except ProposalError as error:
                skipped.append(str(error))
        snapshot, touched = self._build(list(new.values()), remove - new.keys())
        return snapshot, touched, bool(new), skipped

    async def _propose(self, phase, value, baseline, examples, prune=()):
        parent = self.target.snapshot
        try:
            text, touched, adding, skipped = self._text(phase, value, examples, prune)
        except ProposalError as error:
            self._decision(phase, accepted=False, reason=str(error))
            return False
        full = text
        code_diff = ""
        if phase in ("wake", "sleep"):
            try:
                proposal = _patch.parse(value, max_files=3, max_chars=6000)
                if proposal:
                    files = self._read_text(text)
                    writes, deletes = _patch.apply(files, proposal, max_chars=6000, max_modules=4)
                    if phase == "sleep":
                        added = {
                            (
                                "middlewares" if k.startswith("middleware/") else "tools",
                                Path(k).stem,
                            )
                            for k in writes
                            if k != "agent.yaml"
                        }
                        for kind, names in proposal.enable.items():
                            added.update(
                                (kind, n) for n in names if n not in _patch.enabled(files)[kind]
                            )
                        if len(added) > 1:
                            raise _patch.PatchError("Sleep allows one code module")
                    code_diff = _patch.diff(files, writes, deletes)
                    full = self._materialize(text, writes, deletes)
            except _patch.PatchError as error:
                skipped.append(str(error))

        tasks = [t.task for t in baseline]
        label = "probe" if phase == "wake" else phase
        chosen = parent
        results = alone = baseline
        detail = {
            "parent_id": parent.id,
            "text_id": text.id,
            "candidate_id": full.id,
            "skills": sorted(touched),
            "skipped": skipped,
        }
        has_code = full.files != text.files
        if has_code:
            joint = await self._evaluate(full, tasks, label=label)
        if text.files != parent.files:
            alone = await self._evaluate(text, tasks, label=label)
            flips = compare(baseline, alone, touched if phase == "wake" else None)
            detail["text"] = asdict(flips)
            if passes(phase, flips, adding=adding):
                chosen, results = text, alone
        if has_code:
            all_flips = compare(baseline, joint)
            marginal = compare(alone, joint)
            kept = passes(phase, all_flips, adding=True) and code_passes(phase, marginal)
            detail.update(
                code_diff=code_diff,
                joint=asdict(all_flips),
                code_gate=dict(kept=kept, net_beyond_text=marginal.net),
            )
            self._note("code", kept, marginal.net)
            if kept:
                chosen, results = full, joint
        accepted = chosen.id != parent.id
        if "text" in detail:
            self._note("skill" if adding else "delete", accepted, flips.gain)
        if accepted:
            self.target.update(chosen)
            self._remember(results, touched)
            if phase == "wake":
                self.fresh.update(touched & self._skills().keys())
        elif phase == "wake" and "text" in detail:
            self.rejected.append(dict(skills=sorted(touched), gain=flips.gain))
        self._decision(phase, accepted=accepted, **detail)
        return accepted

    def _note(self, kind, kept, gain):
        row = self.book[kind]
        row["proposed"] += 1
        if kept:
            row["kept"] += 1
            row["gain"] += gain

    async def _finish(self):
        """Final replay, removal audit, narrowing, then promotion into the core."""
        train = self._sample(self.benchmark.train, 30)
        tasks = self._sample(self.benchmark.dev, 40) + train
        baseline = await self._evaluate(self.target.snapshot, tasks, label="replay")
        self._remember(baseline)
        # Each removal is compared against the latest accepted version.
        for name in list(self._skills()):
            candidate, touched = self._build([], {name})
            after = await self._evaluate(candidate, tasks, label="audit")
            flips = compare(baseline, after)
            accepted = passes("audit", flips)
            if accepted:
                self.target.update(candidate)
                self._remember(after, touched)
                baseline = after
            self._decision("audit", skill=name, accepted=accepted, **asdict(flips))
        self.suspects = {
            name
            for name in self._skills()
            if len(self.credit[name].harmed) > len(self.credit[name].helped)
        }
        if self.suspects:
            rows = [
                dict(
                    name=k,
                    condition=p.condition,
                    procedure=p.procedure,
                    helped=self._examples(self.credit[k].helped),
                    harmed=self._examples(self.credit[k].harmed),
                )
                for k, p in self._skills().items()
                if k in self.suspects
            ]
            reply = await self._ask(
                "repair", _prompts.REPAIR.format(**self._limits, patches=self._evidence(rows))
            )
            if reply and await self._propose("repair", reply, baseline, []):
                baseline = Results([self.latest[t.task_id] for t in tasks], metric=self.metric)
        await self._consolidate(baseline, train)

    async def _consolidate(self, baseline, train):
        eligible = {}
        for name, p in self._skills().items():
            credit = self.credit[name]
            support = credit.support(p.sources)
            if support >= 3 and len(credit.helped) >= len(credit.harmed):
                eligible[name] = dict(
                    name=name, condition=p.condition, procedure=p.procedure, support=support
                )
        if not eligible:
            self._decision("consolidate", accepted=False, reason="none_eligible")
            return
        core = read_core(self._read_text(self.target.snapshot)[self.core_path])
        prompt = _prompts.CONSOLIDATE.format(
            max_rules=12,
            rule_chars=600,
            rule_words=66,
            core_chars=3000,
            core=_dump(core),
            patches=_dump(list(eligible.values())),
            episodes=self._evidence(self._examples([t.task_id for t in train])),
        )
        value = await self._ask("consolidate", prompt)
        if not value or not value.get("rules"):
            return
        try:
            retire = set()
            lineage = {}
            if not isinstance(value["rules"], list):
                raise ProposalError("Invalid core rules")
            for rule in value["rules"]:
                if not isinstance(rule, dict):
                    raise ProposalError("Invalid core rule")
                names = _names(rule.get("from", []))
                if not names or not names <= eligible.keys():
                    raise ProposalError("Consolidation requires eligible skills")
                key = next_rule_id(core)
                core[key] = text_field(rule, "text", 600)
                lineage[key] = sorted(names)
                retire.update(names)
            if len(core) > 12 or sum(map(len, core.values())) > 3000:
                raise ProposalError("Core budget exceeded")
            candidate, touched = self._build([], retire, core)
        except ProposalError as error:
            self._decision("consolidate", accepted=False, reason=str(error))
            return
        after = await self._evaluate(candidate, [t.task for t in baseline], label="consolidation")
        flips = compare(baseline, after)
        accepted = passes("consolidate", flips)
        if accepted:
            self.target.update(candidate)
            self._remember(after, touched)
        self._decision("consolidate", accepted=accepted, lineage=lineage, **asdict(flips))
