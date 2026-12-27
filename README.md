# CLS-RSI

Official implementation of [CLS-RSI: Complementary Learning Systems for Recursive Self-Improving Agents](https://arxiv.org/abs/2612.35114).

Built on [FlashRSI](https://github.com/RUC-NLPIR/FlashRSI), CLS-RSI improves an agent's prompts, skills, and tools while keeping model weights fixed.

## Quick start

Use Python 3.12 and make sure Docker is running.

```bash
git clone https://github.com/Azhou0/CLS-RSI.git
cd CLS-RSI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py searchqa --check
```

`--check` makes no model calls. The full SearchQA experiment requires a DeepSeek API key.

```bash
export DEEPSEEK_API_KEY="your-api-key"
python main.py searchqa
```

Results are saved in `runs/`. Use `python main.py --help` to see all benchmarks.

## License

[Apache 2.0](LICENSE)
