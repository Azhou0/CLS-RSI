"""Run the FlashRSI lifecycle offline with scripted responses."""

import asyncio
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import pytest
from flashrsi import runner
from flashrsi.agents import MiniAgent
from flashrsi.core import Benchmark, Results, Snapshot, Task, Trajectory

from cls_rsi import CLSRSI
from cls_rsi._gates import Flips, code_passes, compare, passes
from cls_rsi._memory import Credit, loaded, read_core, read_patches
from cls_rsi._patch import PatchError, parse
from main import SOURCES, TRANSFER, configuration, execute, final_snapshot

SKILL = {"name": "check", "op": "add", "condition": "Use for hard questions.", "procedure": "FIX"}
CODE = {
    "files": [
        {
            "path": "middleware/cls_guard.py",
            "content": "async def before_final(answer, ctx):\n    return None\n",
        }
    ],
    "enable": {"middlewares": ["cls_guard"]},
}


class Tiny(Benchmark):
    name = "tiny"
    description = "Deterministic offline QA."
    primary_metric = "accuracy"
    metadata: ClassVar[dict] = {}

    def load(self):
        if self._splits is None:
            self._splits = {
                role: tuple(
                    Task(f"{role}-{i}", question, "right") for i, question in enumerate(rows)
                )
                for role, rows in {
                    "train": [f"hard {i}" for i in range(13)],
                    "dev": ["hard private-dev"],
                    "test": ["hard private-test"],
                }.items()
            }
        return self._splits

    def grade(self, results):
        return tuple(replace(t, metrics={"accuracy": float(t.output == "right")}) for t in results)


def records(directory, label):
    return [
        json.loads(p.read_text())
        for p in sorted((directory / "trajectories").glob(f"*-{label}.json"))
    ]


@pytest.mark.parametrize("rule,code_helps", [("FIX", False), ("BREAK", False), ("FIX", True)])
def test_source_and_frozen_transfer(monkeypatch, tmp_path, rule, code_helps):
    monkeypatch.chdir(tmp_path)
    prompts, attempts = [], []

    async def prepare(cfg, snapshot=None):
        agent = MiniAgent(cfg.agent)
        if snapshot is not None:
            agent.update(snapshot)
        return agent, Tiny()

    async def respond(self, prompt, working_dir=None):
        prompts.append(prompt)
        if prompt.startswith("[CLS-RSI: reflect]"):
            reply = {"edits": [SKILL], "code": CODE}
        elif prompt.startswith("[CLS-RSI: consolidate]"):
            reply = {"rules": [{"text": rule, "from": ["cls-check"]}]}
        else:
            reply = {}
        return Trajectory(output=json.dumps(reply))

    async def solve(self, prompt, working_dir=None):
        attempts.append(prompt)
        files = {p: e.content.decode() for p, e in self.snapshot.files.items()}
        skills = read_patches(files, "skills")
        core = read_core(files["prompts/system.md"])
        calls = [
            {"function": {"name": "read_skill", "arguments": json.dumps({"skill": k})}}
            for k in skills
        ]
        solved = "FIX" in core.values() or any(p.procedure == "FIX" for p in skills.values())
        if code_helps and prompt == "hard 0":
            solved = "middleware/cls_guard.py" in files
        return Trajectory(
            output="right" if solved else "wrong",
            messages=({"role": "assistant", "tool_calls": calls},),
            usage={"model_calls": [{"usage": {"prompt_tokens": 20, "completion_tokens": 1}}]},
        )

    monkeypatch.setattr(runner, "_prepare_target", prepare)
    monkeypatch.setattr(runner.LLM, "_run", respond)
    monkeypatch.setattr(MiniAgent, "_run", solve)
    cfg = configuration("searchqa", check=True)
    asyncio.run(execute(cfg, False))
    source = next(Path("runs").rglob("result.json")).parent
    snapshot = Path(final_snapshot(source, "searchqa"))
    saved = snapshot.read_bytes()
    assert json.loads((source / "result.json").read_text())["test_score"] == 1
    assert attempts.count("hard private-test") == 1 and attempts[-1] == "hard private-test"
    assert not any("private-" in p for p in prompts)
    assert len(records(source, "wake")) == 4
    assert len(records(source, "probe")) == 2  # joint and text-only, never a fresh control
    replication = records(source, "replication_summary")
    assert [row["step"] for row in replication] == [3, 4]
    check = replication[0]["skills"]["cls-check"]
    assert check["tasks"] == 8 and check["loss_on_removal"] >= 7
    decisions = records(source, "decision")
    assert decisions[0]["accepted"] and decisions[0]["code_gate"]["kept"] == code_helps
    assert decisions[0]["code_gate"]["net_beyond_text"] == int(code_helps)
    assert decisions[-1]["kind"] == "consolidate"
    assert decisions[-1]["accepted"] == (rule == "FIX")
    files = Snapshot.load(snapshot).files
    assert ("middleware/cls_guard.py" in files) == code_helps
    assert ("skills/cls-check/SKILL.md" in files) == (rule == "BREAK")
    assert bool(read_core(files["prompts/system.md"].content.decode())) == (rule == "FIX")
    with pytest.raises(ValueError, match="hotpotqa"):
        configuration("musique", source, check=True)
    for target, parent in TRANSFER.items():
        if parent == "searchqa":
            transfer = configuration(target, source, check=True)
            assert transfer.run.mode == "evaluate"
    prev = len(prompts)
    attempts.clear()
    asyncio.run(execute(configuration("nq", source, check=True), False))
    assert attempts == ["hard private-test"] and len(prompts) == prev
    assert saved == snapshot.read_bytes()
    assert all(
        json.loads(result.read_text())["test_score"] == 1
        for result in Path("runs").rglob("result.json")
    )
    report = json.loads(next(Path("runs").rglob("evaluation.json")).read_text())
    assert report["source"]["snapshot_id"] == snapshot.stem
    monkeypatch.setenv("TARGET_MODEL", cfg.agent.llm.model_name + "-other")
    with pytest.raises(ValueError, match="TARGET_MODEL"):
        configuration("nq", source, check=True)
    monkeypatch.setenv("TARGET_MODEL", cfg.agent.llm.model_name)
    (source / "result.json").write_text(
        json.dumps({"status": "error", "snapshot_id": snapshot.stem})
    )
    with pytest.raises(ValueError, match="completed"):
        configuration("nq", source, check=True)


def test_defaults():
    assert SOURCES == {"searchqa": 4, "hotpotqa": 4, "terminal_bench": 8}
    assert configuration("searchqa", check=True).agent.llm.max_tokens == 16384
    assert configuration("terminal_bench", check=True).agent.max_turns == 100
    with pytest.raises(ValueError, match="from-run"):
        configuration("nq", check=True)


def test_overlapping_test_id_rejected():
    cfg = configuration("searchqa", check=True)
    bench = Tiny()
    splits = bench.load()
    splits["test"] = (bench.train[0],)
    with pytest.raises(ValueError, match="unique across"):
        CLSRSI(
            cfg.algorithm,
            target=MiniAgent(cfg.agent),
            worker=runner.LLM(cfg.algorithm.worker),
            benchmark=bench,
        )


def test_credit_requires_real_skill_call_and_unique_pairs():
    t = Trajectory(
        task=Task("a", "question", "right"),
        metrics={"score": 0.0},
        messages=({"role": "assistant", "content": "cls-check"},),
    )
    assert not loaded(t, ["cls-check"])
    before = Results([t], metric="score")
    after = Results([replace(t, metrics={"score": 1.0})], metric="score")
    assert compare(before, after).net == 1
    assert not passes("wake", compare(before, after, {"cls-check"}))
    with pytest.raises(ValueError):
        compare(before, Results([replace(t, task=Task("b", "question", "right"))], metric="score"))
    with pytest.raises(ValueError):
        compare(Results([t, t], metric="score"), Results([t, t], metric="score"))


def test_paper_gates():
    gain = Flips(1, 0, 1, 0, 12, False)
    assert code_passes("wake", gain)
    assert not code_passes("wake", replace(gain, tasks=13))
    assert code_passes("wake", replace(gain, wins=2, tasks=25))
    tie = Flips(0, 0, 0, 0, 12, False)
    assert passes("sleep", tie)
    assert not passes("sleep", tie, adding=True)
    assert passes("sleep", replace(tie, no_more_tokens=True), adding=True)
    assert not code_passes("sleep", tie)
    assert passes("consolidate", replace(tie, losses=2, no_more_tokens=True))
    assert not passes("consolidate", replace(tie, losses=3, no_more_tokens=True))
    assert not passes("consolidate", replace(tie, losses=1))


@pytest.mark.parametrize(
    "code",
    [
        {"files": [{"path": "../agent.yaml", "content": "x"}]},
        {"files": [{"path": "runtime/agent.py", "content": "x"}]},
        {"enable": {"tools": 3}},
    ],
)
def test_invalid_code_is_rejected(code):
    with pytest.raises(PatchError):
        parse({"code": code}, max_files=3, max_chars=6000)


def test_paired_rates_and_support():
    # Eqs. (1) and (2) use all paired tasks, not only loads or former successes.
    def scores(values):
        return Results(
            [
                Trajectory(task=Task(str(i), "q", "a"), metrics={"score": v})
                for i, v in enumerate(values)
            ],
            metric="score",
        )

    before = scores([1, 0, 0, 1])
    flips = compare(before, scores([0, 1, 1, 1]), {"cls-absent"}).record()
    assert (flips["wins"], flips["losses"], flips["credited_net"]) == (2, 1, 0)
    assert flips["nfr"] == flips["accuracy_delta"] == 0.25
    with pytest.raises(ValueError, match="binary"):
        compare(before, scores([1, 0.5, 0, 1]))
    c = Credit(tasks={"a": True, "b": True, "c": False})
    assert not c.eligible
    c.tasks["c"] = True
    assert c.eligible
    c.harmed.add("b")
    assert not c.eligible
    c.helped.add("a")
    assert c.eligible


def test_six_batches_and_final_sleep(monkeypatch, tmp_path):
    """Appendix D.1. Exercise Figure 7's edit sequence with synthetic outcomes."""
    cfg = configuration("terminal_bench", check=True)
    bench = Tiny()
    bench._splits = {
        role: tuple(Task(f"{role}-{i}", f"{role} {i}", "right") for i in range(n))
        for role, n in (("train", 44), ("dev", 15), ("test", 30))
    }
    old = ["a", "b", "c"]
    windows = []

    async def respond(self, prompt, working_dir=None):
        assert not re.search(r'"question": "(dev|test) [0-9]+', prompt)
        reply = {}
        if prompt.startswith("[CLS-RSI: reflect]") and algo.step == 1:
            reply = {"edits": [dict(SKILL, name=k) for k in old]}
        if prompt.startswith("[CLS-RSI: meta]"):
            windows.append(set(re.findall(r'"task_id": "train-(\d+)"', prompt)))
            if algo.step == 6:
                reply = {
                    "delete": old,
                    "skills": [
                        dict(SKILL, name=k, source_task_ids=["train-24", "train-25", "train-26"])
                        for k in ("d", "e")
                    ],
                }
        if prompt.startswith("[CLS-RSI: repair]"):
            assert algo.suspects == {"cls-d", "cls-e"}
            assert all(set(c.tasks) <= algo.ids.keys() for c in algo.credit.values())
            reply = {
                "edits": [
                    {"name": "d", "op": "delete"},
                    dict(SKILL, name="e", op="revise", procedure="narrow"),
                ]
            }
        if prompt.startswith("[CLS-RSI: consolidate]"):
            reply = {"rules": [{"text": "narrow", "from": ["e"]}]}
        return Trajectory(output=json.dumps(reply))

    async def solve(self, prompt, working_dir=None):
        split, index = prompt.split()
        assert split != "test"
        i = int(index)
        files = {k: f.content.decode() for k, f in self.snapshot.files.items()}
        skills = read_patches(files, "skills")
        core = read_core(files["prompts/system.md"])
        solved = split == "dev" or 8 <= i < 16 or i >= 32
        if len(skills) == 3 and i < 8:
            solved = True
        if set(skills) == {"cls-d", "cls-e"}:
            solved = split == "dev" or not 32 <= i < 36
        if "narrow" in core.values() or any(s.procedure == "narrow" for s in skills.values()):
            solved = True
        calls = [{"function": {"name": "read_skill", "arguments": {"skill": k}}} for k in skills]
        return Trajectory(
            output="right" if solved else "wrong",
            messages=({"role": "assistant", "tool_calls": calls},),
        )

    monkeypatch.setattr(runner.LLM, "_run", respond)
    monkeypatch.setattr(MiniAgent, "_run", solve)
    algo = CLSRSI(
        cfg.algorithm,
        target=MiniAgent(cfg.agent),
        worker=runner.LLM(cfg.algorithm.worker),
        benchmark=bench,
    )
    algo._run_dir = tmp_path
    for name in ("trajectories", "working", "snapshots"):
        (tmp_path / name).mkdir()
    final = asyncio.run(algo.evolve())
    assert windows == [set(map(str, range(24))), set(map(str, range(24, 44)))]
    assert [len(r["trajectories"]) for r in records(tmp_path, "meta_base")] == [39, 35]
    assert [r["step"] for r in records(tmp_path, "replication_summary")] == [3, 6]
    assert set(algo.latest) == set(algo.ids)
    assert [len(r["trajectories"]) for r in records(tmp_path, "wake")] == [8, 8, 8, 8, 8, 4]
    assert [r["kind"] for r in records(tmp_path, "decision") if r["accepted"]] == [
        "wake",
        "sleep",
        "repair",
        "consolidate",
    ]
    assert not algo._skills()
    assert read_core(final.files["prompts/system.md"].content.decode()) == {"r1": "narrow"}
