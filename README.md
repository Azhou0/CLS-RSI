# CLS-RSI

**Complementary Learning Systems for Recursive Self-Improving Agents**

This is a compact implementation of the paper's main experiment. A Worker edits MiniAgent's skills, instructions, tools and middleware. The model weights stay fixed. Each source run starts from the same MiniAgent and ends with one snapshot for source testing and frozen transfer.

| Source | Train / dev / test | Wake batch | Frozen transfer (test tasks) |
| --- | --- | --- | --- |
| SearchQA | 400 / 200 / 1,400 | 4 | NQ (300), TriviaQA (300), OfficeQA Pro (53) |
| HotpotQA | 150 / 300 / 300 | 4 | MuSiQue (120), DeepSearchQA (50) |
| Terminal-Bench 2.0 | 44 / 15 / 30 | 8 | SWE-bench Verified (200) |

## Setup

Use Python 3.12, Git and a running Docker daemon with Linux containers. Terminal-Bench also uses Docker Compose. The runner pins [FlashRSI](https://github.com/RUC-NLPIR/FlashRSI/tree/4ef9946ff7e7a1dcb70d42047107bc3426281f7d) and its [prepared splits](https://huggingface.co/datasets/RUC-NLPIR/FlashRSI/tree/5976205472dde244a54652715aec9b3bcc721fc7).

```bash
git clone https://github.com/Azhou0/CLS-RSI.git
cd CLS-RSI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py searchqa --check
```

Install only the extras for the benchmarks you plan to run.

```bash
# Terminal-Bench
python -m pip install 'harbor==0.23.0'
# SWE-bench Verified
python -m pip install 'swebench @ git+https://github.com/SWE-bench/SWE-bench.git@02e7a74ffd0b707aab73d203fe87bdc7c76afc8e'
# DeepSearchQA
python -m pip install 'google-genai>=1.75,<2'
```

Append `--check` to any run command to load the splits and check setup without calling models. This may download data. It does not test credentials or run task containers. To run the offline regression tests, install `pytest` and run `python -m pytest -q`.

## Run the main experiment

Set `DEEPSEEK_API_KEY` in your environment. The paper uses DeepSeek V4.1 Flash as the Target and DeepSeek V4 Pro as the Worker. The default API identifiers are `deepseek-flash` and `deepseek-v4-pro`. Set `TARGET_MODEL`, `WORKER_MODEL` and `DEEPSEEK_BASE_URL` if your endpoint uses different names. Check which model revisions the aliases serve. DeepSearchQA additionally needs `SERPER_API_KEY`, `JINA_API_KEY` and `GEMINI_API_KEY` for search, page reading and judging.

Each command below performs a full source run, including repeated evaluation and a final test. These runs can incur substantial API and container costs. Use an isolated machine for generated code and benchmark tasks.

```bash
python main.py searchqa
python main.py hotpotqa
python main.py terminal_bench
```

Set the three variables below to the **run directories** printed by the corresponding commands. Transfer checks the source, dataset revision, batch size, Target model and final snapshot ID. It runs the read-only snapshot on the transfer test split without creating a Worker.

```bash
SQ=runs/REPLACE_WITH_SEARCHQA_RUN
HP=runs/REPLACE_WITH_HOTPOTQA_RUN
TB=runs/REPLACE_WITH_TERMINAL_BENCH_RUN

python main.py nq           --from-run "$SQ"
python main.py triviaqa     --from-run "$SQ"
python main.py officeqa_pro --from-run "$SQ"
python main.py musique      --from-run "$HP"
python main.py deepsearchqa --from-run "$HP"
python main.py swe_bench    --from-run "$TB"
```

The CLI prints scores on a 0–100 scale. In `result.json`, read `test_metrics` on a 0–1 scale. Use `exact_match` for context QA, `reward` for Terminal-Bench, `resolved` for SWE-bench and `accuracy` for OfficeQA Pro and DeepSearchQA. For DeepSearchQA the upstream `test_score` is F1. The CLI selects whole-question accuracy for the paper comparison. Check web retrieval traces for answer-key exposure before interpreting live search results.

## Protocol and reproducibility

- **Wake** compares candidates with stored outcomes on the same batch. A text edit needs at least one net win on tasks that loaded a changed skill before or after the edit. Code also needs an 8 percentage point improvement over text alone, or over the incumbent for a code-only proposal. A rejected code change can leave a valid text edit in place.
- **Sleep** runs every three batches and at the last batch. It rechecks up to four new skills on up to eight training attempts each. The Worker can merge, prune or distill skills and propose one code module. The gate uses up to 30 dev and 16 window tasks. Additions need a net win or a tie with no higher token cost. Code must contribute a further net win over text.
- **Final replay** uses up to 40 dev and 30 train tasks to audit, narrow and consolidate skills. Promotion requires three solved tasks beyond the examples that motivated the skill and at least as many helped as harmed. A new core may lose up to `ceil(sqrt(0.09 * n))` tasks only if token cost does not increase. Test outcomes never guide edits.

This release reconstructs Algorithm 1. It uses the paper's stored Wake scores and percentage-point code threshold, which differ from the later v3.4 defaults. The seed (`--seed 42` by default) controls sampling. Model responses, live retrieval and task environments can vary. The repository contains no historical run artifacts or independently reproduced scores.

Inspect `config.yaml`, `trajectories/*-decision.json` and `snapshots/<snapshot_id>.json` inside each run directory. Keep run artifacts private because they can contain task text, model outputs and generated code.

## License

[Apache-2.0](LICENSE). External datasets, models and dependencies retain their own terms.
