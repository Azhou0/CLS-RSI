"""Run one paper source or evaluate its final snapshot on a transfer benchmark."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import yaml
from flashrsi import runner
from flashrsi._records import _redact, _secrets
from flashrsi.config import load_config
from flashrsi.core import Snapshot

from cls_rsi import CLSRSI

# §4.1 and Table 1 give the routes. Appendix A, Table 7 gives source batch sizes.
REVISION = "5976205472dde244a54652715aec9b3bcc721fc7"
SOURCES = {"searchqa": 4, "hotpotqa": 4, "terminal_bench": 8}
TRANSFER = {
    "nq": "searchqa",
    "triviaqa": "searchqa",
    "musique": "hotpotqa",
    "swe_bench": "terminal_bench",
    "officeqa_pro": "searchqa",
    "deepsearchqa": "hotpotqa",
}
COUNTS = {
    "searchqa": (400, 200, 1400),
    "hotpotqa": (150, 300, 300),
    "terminal_bench": (44, 15, 30),
    "nq": (150, 150, 300),
    "triviaqa": (150, 150, 300),
    "musique": (150, 150, 120),
    "swe_bench": (200, 100, 200),
    "officeqa_pro": (53, 27, 53),
    "deepsearchqa": (600, 250, 50),
}


def final_snapshot(directory, source):
    """§3.1, Eq. (3). Transfer uses the final H_S, never a test-selected checkpoint."""
    saved = yaml.safe_load((directory / "config.yaml").read_text())
    if (
        saved["algorithm"]["name"] != "cls_rsi"
        or saved["benchmark"]["name"] != source
        or saved["benchmark"]["dataset"]["revision"] != REVISION
        or saved["algorithm"]["batch_size"] != SOURCES[source]
    ):
        raise ValueError(f"Expected a CLS-RSI run on {source} at the pinned data revision")
    if saved["agent"]["llm"]["model_name"] != os.getenv("TARGET_MODEL", "deepseek-flash"):
        raise ValueError("Set TARGET_MODEL to the model used in the source run")
    result = json.loads((directory / "result.json").read_text())
    key = result.get("snapshot_id", "")
    if result["status"] != "finished" or not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("A completed source run is required")
    path = directory / "snapshots" / f"{key}.json"
    if Snapshot.load(path).id != key:
        raise ValueError("Snapshot does not match the source run")
    return str(path.resolve())


def configuration(name, source_run=None, seed=42, check=False):
    def secret(key):
        if check:
            return "offline-preflight"
        if not os.getenv(key):
            raise ValueError(f"Set {key} before running this benchmark")
        return os.environ[key]

    run = {"output_dir": "runs"}
    if name in TRANSFER:
        if source_run is None:
            raise ValueError(f"Use --from-run with the completed {TRANSFER[name]} run directory")
        run.update(mode="evaluate", snapshot=final_snapshot(source_run, TRANSFER[name]))
    elif source_run is not None:
        raise ValueError("--from-run is for frozen transfer only")
    profile = "terminal_bench_2_0" if name == "terminal_bench" else name
    benchmark = {
        "name": name,
        "split": "auto",
        "dataset": {"source": "RUC-NLPIR/FlashRSI", "revision": REVISION, "config": profile},
    }
    if name == "deepsearchqa":
        benchmark.update(
            retrieval={
                "provider": "serper",
                "api_key": secret("SERPER_API_KEY"),
                "reader": {"provider": "jina", "api_key": secret("JINA_API_KEY")},
            },
            judge={
                "provider": "google",
                "llm": {"model_name": "gemini-2.5-flash", "api_key": secret("GEMINI_API_KEY")},
            },
        )
    key = secret("DEEPSEEK_API_KEY")
    base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    long = name in {"terminal_bench", "swe_bench", "officeqa_pro", "deepsearchqa"}
    agent = {
        "name": "miniagent",
        "max_turns": 100 if long else 10,
        "timeout": 3600 if long else 600,
        "llm": {
            "model_name": os.getenv("TARGET_MODEL", "deepseek-flash"),
            "base_url": base,
            "api_key": key,
            "max_tokens": 16384 if name == "searchqa" else 32768,
            "reasoning_effort": "high",
            "llm_max_retries": 1,
        },
    }
    cfg = {"run": run, "agent": agent, "benchmark": benchmark}
    if name in SOURCES:
        cfg["algorithm"] = {
            "name": "cls_rsi",
            "seed": seed,
            "batch_size": SOURCES[name],
            "worker": {
                "type": "llm",
                "timeout": 600,
                "max_retries": 1,
                "llm": {
                    "model_name": os.getenv("WORKER_MODEL", "deepseek-v4-pro"),
                    "base_url": base,
                    "api_key": key,
                    "max_tokens": 32768,
                    "reasoning_effort": "high",
                },
            },
        }
    return load_config(overrides=cfg)


async def execute(cfg, check):
    runner._ALGORITHMS[CLSRSI.name] = CLSRSI
    transfer = cfg.run.get("mode") == "evaluate"
    name = cfg.benchmark.name
    if check:
        if transfer:
            _, benchmark = await runner._prepare_evaluation(cfg)
        else:
            benchmark = (await runner._prepare(cfg)).benchmark
        counts = tuple(len(split) for split in (benchmark.train, benchmark.dev, benchmark.test))
        if counts != COUNTS[name]:
            raise ValueError(f"{name} split sizes {counts} differ from {COUNTS[name]}")
        print(f"{name} train/dev/test {counts}. No model calls. Credentials untested.")
        return
    directory, result = await (runner._evaluate(cfg) if transfer else runner._run(cfg))
    metric = "accuracy" if name == "deepsearchqa" else result["primary_metric"]
    print(f"{name} {metric} {100 * result['test_metrics'][metric]:.2f}  n={result['test_tasks']}")
    print(f"Snapshot {result['snapshot_id']}\nRun {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=[*SOURCES, *TRANSFER])
    parser.add_argument("--from-run", type=Path, help="Completed source run directory for transfer")
    parser.add_argument("--seed", type=int, default=42, help="Seed for training samples")
    parser.add_argument(
        "--check", action="store_true", help="Check setup and splits without model calls"
    )
    args = parser.parse_args()
    try:
        cfg = configuration(args.benchmark, args.from_run, args.seed, args.check)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    try:
        asyncio.run(execute(cfg, args.check))
    except Exception as error:  # noqa: BLE001 - redact provider errors at the CLI boundary
        parser.error(_redact(str(error), _secrets(cfg) + _secrets(os.environ)))


if __name__ == "__main__":
    main()
