# Agentic MCTS

A pure-Python, `asyncio`-based planning runtime that replaces greedy linear LLM agent loops (`think → act → observe`) with **Monte Carlo Tree Search (UCB1)** at inference time.

An LLM **Policy** proposes $K$ candidate next actions, a **deterministic verifier** (`Task.apply`) filters out illegal or hallucinated steps before they enter the tree, and a **Value function** (deterministic terminal check + LLM **Critic**) scores states so UCB1 can explore alternatives, prune dead ends, and backtrack.

> **Honest positioning:** Tree search over LLM reasoning is an established idea (e.g., *Tree of Thoughts*, *Language Agent Tree Search / LATS*, *Reasoning-via-Planning / RAP*). This repository is a clean-room, framework-free implementation focused on engineering rigor: `asyncio` concurrency with virtual loss, strict compute budgets, deterministic verification, and auditable JSONL traces.

---

## Architecture

```mermaid
flowchart TD
    Root["Root State"] --> Select["1. Select (UCB1 + Virtual Loss)"]
    Select --> Expand["2. Expand (LLM Policy proposes K actions)"]
    Expand --> Filter{"Task.apply() Deterministic Check"}
    Filter -- "Illegal / Wrong Math" --> Drop["Discard Child"]
    Filter -- "Valid State" --> Eval["3. Evaluate (Deterministic Terminal Check + LLM Critic)"]
    Eval -- "score < prune_threshold" --> Prune["Mark Pruned"]
    Eval -- "score >= prune_threshold" --> Backprop["4. Backpropagate (visits, total_value)"]
    Backprop --> Budget{"Budget Remaining?"}
    Budget -- "Yes" --> Select
    Budget -- "No / Solved" --> Result["Best Path + JSONL Trace"]
```

### Key Design Properties
- **No agent frameworks**: Built with Python 3.10+ stdlib and `httpx` only.
- **Anti-hallucination by construction**: `Task.apply()` validates every proposed action deterministically (e.g., exact `Fraction` arithmetic and multiset checks in Game of 24) before it can become a tree node.
- **Parallel search with virtual loss**: `engine.py` dispatches concurrent leaf expansions and critic evaluations via `asyncio.gather` + `asyncio.Semaphore`, using temporary `virtual_loss` so parallel workers explore distinct branches.
- **Hard budgets everywhere**: Every run enforces `max_iterations`, `max_llm_calls`, `max_total_tokens`, `per_call_timeout_s`, and `wall_clock_timeout_s`.
- **Full auditability**: Every run writes a structured JSONL event log (`run_start`, `select`, `llm_call`, `expand`, `evaluate`, `backprop`, `prune`, `budget_stop`, `run_end`) to `traces/`.

---

## Repository Layout

```text
agentic-mcts/
├── LICENSE                    # MIT License
├── README.md
├── pyproject.toml
├── requirements.txt           # Runtime dependencies (httpx)
├── requirements-dev.txt       # Dev/test dependencies (pytest, pytest-asyncio, ruff)
├── .env.example               # Example environment variables for API keys
├── configs/
│   └── game24.json            # Search & LLM configuration
├── results/
│   └── game24/                # Frozen dev (30) and eval (100) puzzle sets
├── src/agentic_mcts/
│   ├── core/                  # node.py, mcts.py, engine.py, budget.py, config.py
│   ├── llm/                   # base.py, openai_compat.py, anthropic.py, cache.py, mock.py
│   ├── tasks/                 # base.py (Task protocol), game24.py, humaneval.py
│   ├── tools/                 # sandbox.py
│   ├── baselines/             # zero_shot.py, cot.py, react_greedy.py, best_of_n.py
│   ├── eval/                  # benchmarks.py, stats.py, trace.py, visualizer.py
│   └── cli.py                 # CLI entrypoint
├── tests/                     # Offline deterministic test suite (MockLLMClient)
└── traces/                    # Raw JSONL traces & response cache (gitignored)
```

---

## Quickstart

### 1. Install
Python **3.10+** is required.

```powershell
# Editable install (recommended)
python -m pip install -e ".[dev]"

# Or using requirements files
python -m pip install -r requirements-dev.txt
```

### 2. Configure Environment (Optional for Cloud APIs)
For local inference with Ollama, no API key is needed. For OpenAI-compatible or Anthropic endpoints, copy `.env.example` to `.env` and add your key:

```powershell
copy .env.example .env
```

### 3. Run Offline Tests & Lint
All tests run completely offline using `MockLLMClient`:

```powershell
pytest -v
ruff check .
ruff format --check src tests
```

---

## Running Live with Local Ollama

1. Start the Ollama server:
   ```powershell
   ollama serve
   ```
2. Pull a model (e.g. `qwen2.5:7b-instruct` or the default `qwen2.5:3b-instruct` in `configs/game24.json`):
   ```powershell
   ollama pull qwen2.5:7b-instruct
   ```
3. Run MCTS on a Game of 24 puzzle:
   ```powershell
   python -m agentic_mcts.cli --model "qwen2.5:7b-instruct" --puzzle "1,2,3,4" --no-cache
   ```

### Running with an OpenAI-Compatible API
```powershell
$env:OPENAI_API_KEY = "your-api-key"
python -m agentic_mcts.cli --base-url "https://api.openai.com/v1" --model "gpt-4o-mini" --puzzle "1,2,3,4"
```

---

## Benchmark Results (Game of 24, `dev_set.json` — 30 Puzzles)

Measured on `results/game24/dev_set.json` with local Ollama (`qwen2.5:3b-instruct`, seed `0`, `parallel_leaves=2`, `max_concurrency=4`), saved in `results/game24/dev_curve/curve_seed_0.json`:

| Budget (LLM calls) | Method | Solved | Accuracy | 95% Wilson CI | Mean Calls | Mean Tokens |
|---:|---|---:|---:|---|---:|---:|
| 15 | `best_of_n` | 2 / 30 | 6.7% | [0.0185, 0.2132] | 14.4 | 2,873 |
| 15 | `mcts` | 1 / 30 | 3.3% | [0.0059, 0.1667] | 15.0 | 2,494 |
| 30 | `best_of_n` | 2 / 30 | 6.7% | [0.0185, 0.2132] | 28.4 | 5,663 |
| 30 | `mcts` | 1 / 30 | 3.3% | [0.0059, 0.1667] | 29.5 | 5,456 |
| 60 | `zero_shot` | 0 / 30 | 0.0% | [0.0000, 0.1135] | 1.0 | 85 |
| 60 | `cot` | 0 / 30 | 0.0% | [0.0000, 0.1135] | 1.0 | 390 |
| 60 | `react_greedy` | 0 / 30 | 0.0% | [0.0000, 0.1135] | 2.9 | 576 |
| 60 | `best_of_n` | 2 / 30 | 6.7% | [0.0185, 0.2132] | 56.4 | 11,264 |
| 60 | `mcts` | 1 / 30 | 3.3% | [0.0059, 0.1667] | 58.5 | 11,386 |

**Takeaway:** On a small 3B model (`qwen2.5:3b-instruct`), single-pass and greedy baselines (`zero_shot`, `cot`, `react_greedy`) solve `0 / 30` puzzles, while compute-matched `mcts` (`3.3%`) and `best_of_n` (`6.7%`) solve puzzles via search/sampling. MCTS is bottlenecked here by the 3B critic's value calibration (mis-scoring valid intermediate states low, causing early pruning) and single-step proposal accuracy.

### Critic Pruning Ablation (5-Puzzle `dev_set.json` Slice, `models/gemini-3.5-flash-lite`)

| Budget (calls) | Method | `prune_threshold` | Solved | Accuracy | Mean Calls | Mean Tokens |
|---:|---|---:|---|---:|---:|---:|
| 45 | `best_of_n` | — | 0 / 5 | 0.0% | 43.0 | 8,028 |
| 45 | `mcts` | `0.1` | 0 / 5 | 0.0% | 45.0 | 8,285 |
| 45 | `mcts` | `0.0` | 1 / 5 | 20.0% | 21.6 | 3,876 |

Disabling hard critic pruning (`prune_threshold: 0.1 → 0.0`) prevented noisy `0.0` critic scores from permanently killing valid branches, allowing MCTS to solve `[5, 7, 8, 9]` (`9 - 7 = 2; 5 - 2 = 3; 3 * 8 = 24`) in 28 calls where `zero_shot`, `cot`, `react_greedy`, and `best_of_n` all failed.

---

## Project Status & Roadmap

- [x] **Phase 0–4**: MCTS core, Game of 24 task, OpenAI-compatible client, on-disk cache, JSONL traces, CLI, and parallel `asyncio` engine with virtual loss.
- [x] **Phase 5 (Dev Benchmark)**: Baselines (`zero_shot`, `cot`, `react_greedy`, `best_of_n`), Wilson CI stats, frozen dev/eval datasets, and 30-puzzle `dev_set.json` benchmark (`qwen2.5:3b-instruct`).
- [ ] **Phase 6**: Resource-limited subprocess sandbox and HumanEval code-generation subset.
- [ ] **Phase 7**: Tree visualizer (`.dot` / Mermaid / ASCII), ablation studies, and benchmark result plots.

---

## License

MIT — see [LICENSE](LICENSE).
