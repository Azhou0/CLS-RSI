# CLS-RSI

**[Complementary Learning Systems for Recursive Self-Improving Agents](https://arxiv.org/abs/2612.35114v2)** · [Paper to code](#paper-to-code)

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

The CLI prints scores on a 0–100 scale. In `result.json`, read `test_metrics` on a 0–1 scale. Use `exact_match` for context QA, `reward` for Terminal-Bench, `resolved` for SWE-bench and `accuracy` for OfficeQA Pro and DeepSearchQA. For DeepSearchQA the upstream `test_score` is F1. The CLI uses whole-question accuracy for comparison with Table 1. The paper calls this an official score without naming the field. To calculate the overall mean, give each of the nine benchmark scores equal weight. Check web retrieval traces for answer-key exposure before interpreting live search results.

## Paper to code

Read [Algorithm 1 and Table 6](https://arxiv.org/pdf/2612.35114v2#page=19) alongside [`CLSRSI.evolve`](cls_rsi/__init__.py#L72). The references below follow arXiv v2. Each run has one source.

| Paper | Implementation | What to check |
| --- | --- | --- |
| [Fig. 2, §3.1](https://arxiv.org/pdf/2612.35114v2#page=4) | [Split checks](cls_rsi/__init__.py#L60), [training history](cls_rsi/__init__.py#L109) | IDs are disjoint. Only train examples enter the Worker history. Dev scores gate edits. Test runs after evolution. |
| [§3.1, Eqs. (1)–(2)](https://arxiv.org/pdf/2612.35114v2#page=5) | [`compare`](cls_rsi/_gates.py#L42), [`Flips.record`](cls_rsi/_gates.py#L31) | Pair binary scores by task ID. For N pairs, accuracy change is (wins − losses) / N and NFR is losses / N. |
| [§3.2, Alg. 1 lines 2–4](https://arxiv.org/pdf/2612.35114v2#page=5) | [`_wake`](cls_rsi/__init__.py#L203), [Worker prompt](cls_rsi/_prompts.py#L23), [code checks](cls_rsi/_patch.py#L158) | Compare against stored batch outcomes on failures and sampled successes. A short prompt rule and a longer procedure both use an on-demand skill. Only consolidation writes always-on rules. |
| §3.2, Eq. (4), lines 5–7 | [`_propose`](cls_rsi/__init__.py#L411), [`loaded`](cls_rsi/_memory.py#L202), [`code_passes`](cls_rsi/_gates.py#L83) | Text needs one net win on pairs that loaded a changed skill on either side. Code counts all pairs and needs another 8 percentage points over text alone or the incumbent. Text can survive a failed code gate. |
| [§3.3, lines 8–10](https://arxiv.org/pdf/2612.35114v2#page=6) | [`_replicate`](cls_rsi/__init__.py#L238), [`_sleep`](cls_rsi/__init__.py#L261), [Worker prompt](cls_rsi/_prompts.py#L127) | Every third and last batch, remove up to four recent skills one at a time on up to eight recent loads each. A net loss of at least one supports retention. Otherwise propose pruning unless the Worker keeps or merges the skill. |
| §3.3, Eq. (6), lines 11–15 | [`passes`](cls_rsi/_gates.py#L68), [token accounting](cls_rsi/_memory.py#L188) | Score on dev and the whole training window. Require nonnegative net gain. Adding a skill or code requires a win or a tie with no token increase. At most one code module can be added and it must beat text alone by at least one task net. |
| §3.3, line 17 and Table 6 | [`_finish`](cls_rsi/__init__.py#L502), [eligibility](cls_rsi/_memory.py#L75), [`_consolidate`](cls_rsi/__init__.py#L541) | Audit removals and narrow skills implicated in regressions. Promotion needs three distinct solved training tasks that loaded the skill and at least as many helped as harmed. A core change may lose up to `ceil(sqrt(0.09 * N))` tasks only at equal or lower token cost. |
| [§4.1, Table 1](https://arxiv.org/pdf/2612.35114v2#page=7), [Table 7](https://arxiv.org/pdf/2612.35114v2#page=20), line 18 | [Routes](main.py#L20), [`final_snapshot`](main.py#L42), [models](main.py#L64), [evaluation](main.py#L135) | Freeze the final snapshot for all transfers. Table 1 and §4.1 include DeepSearchQA, which Table 7 omits. |
| [Fig. 7 and Appendix D.1](https://arxiv.org/pdf/2612.35114v2#page=21) | [Synthetic regression test](tests/test_main.py#L251) | Six batches of 8, 8, 8, 8, 8 and 4 tasks. Sleep runs after batches 3 and 6. The final window can replace skills before removal checks, repair and promotion. The test exercises these transitions with scripted outputs. |

### Reproduction details

- Eqs. (3), (5) and (7) describe the objective, selection bias and scope of a promoted rule. They introduce no additional acceptance tests. The NFR in a decision record covers that candidate's paired tasks. Figure 3b instead compares the initial and final harnesses on matched test questions.
- The paper leaves replay sample sizes open. This implementation samples up to 30 dev tasks per window, then up to 40 dev and 30 train tasks for final replay. It requires three cited training examples for skills written during Sleep. This is separate from the three solved loads required for promotion in Table 6.
- `--seed 42` controls sampling. Model versions, search results and container environments can change. The release reconstructs the main algorithm and does not include historical runs, the separate survey counted in Table 5, or ablation experiments.

Inspect `config.yaml`, `trajectories/*-decision.json` and `snapshots/<snapshot_id>.json` inside each run directory. Keep run artifacts private because they can contain task text, model outputs and generated code.

## License

[Apache-2.0](LICENSE). External datasets, models and dependencies retain their own terms.
