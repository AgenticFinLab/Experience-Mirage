# Experiment guide

For the reported numbers, start with [offline reproduction](reproduction.md). For new model decisions, follow [installation](installation.md) and [data preparation](datasets.md). Run commands from the repository root.

## Historical trades

~~~bash
python examples/historical_evaluation/run.py
~~~

This starts with recorded trades. For each decision we compare the chosen trade with holding, equal weighting, inverse volatility and neutral mean-variance optimization. The opening holdings, date and subsequent market move stay fixed. In each arm we deduct trading costs before applying the market move. Contribution is the difference in net returns. The main sign comparison requires both magnitudes to reach 50 basis points. Rankings use the paired sample. See [attribution settings](../configs/attribution.yaml) and [cost and threshold settings](../configs/sensitivity.yaml).

## Rolling accounts

The main grid crosses `hy3`, `doubao_pro` and `glm_5_3_flash` with `portbench`, `sp500` and `ff49`. For each method, start two empty accounts. Change only `--feedback` between `outcome` and `attribution`. An episode becomes available after its outcome matures. The last open episode is censored. The return comparison allows later positions and memory to diverge.

~~~bash
python examples/rolling_evaluation/run.py --model hy3 --market ff49 --method reflexion --feedback outcome --months 3
python examples/rolling_evaluation/run.py --model hy3 --market ff49 --method reflexion --feedback attribution --months 3
~~~

These short examples use local prices and mock responses. Omit `--months` for the full 48 decisions. With `--backend real` each account can issue many paid requests. Each combination writes to its own directory under `outputs/rolling/`. Use a new draw for each independent repetition.

- The primary methods are `reflexion`, `mem0`, `finmem` and `agemem`. The mixed-feedback analysis covers `memharness` and `experience-following`.
- Additional GLM pairs use FinMem on PortBench for draws 2–6, Mem0 on SP500 and Reflexion on FF49 for draws 2–4. Repeat draws 2 and 3 with `--implementation full` for each method and both feedback modes. Match the four accounts before comparing the two feedback effects. See [account pairs](../results/formation/repetitions/rolling_pairs.csv).
- For the earlier MemHarness window, use `--start 2018-01-01 --end 2022-01-01` and the default 48 decisions. Cross each feedback mode with `--selector authentic` and `--selector shuffled`. Add one `--selector budget` account for each model and market. The latter omits retrieval. [Temporal settings](../configs/temporal.yaml) preserve the historical shuffle keys.

[Rolling settings](../configs/rolling.yaml) hold the model identifiers, account parameters, window, costs and method-specific overrides. See [memory settings](../configs/memory.yaml), [memory operations](../experience_mirage/memory/) and [actor prompts](../experience_mirage/llm/prompts.py) for the exact inputs.

## Fixed-state and selection experiments

The commands below enumerate the design. They require the inference dependencies, including PortBench. Add `--real` only to send requests. For a small run select a model and use `--draw 1 --limit 1` and a single `--condition`. One target can still require several calls. Output files under `outputs/inference/` include prompts, responses, validity and scores. Use `--output` for a separate file when running another attempt. A token-budget change via `--max-tokens` defines a separate run.

~~~bash
python examples/memory_formation/run.py --task feedback --model hy3 --market ff49
python examples/memory_formation/run.py --task references --model glm_5_3_flash
python examples/controlled_experiments/run.py --task generated --model doubao_pro
python examples/controlled_experiments/run.py --task evidence --model hy3 --market sp500
python examples/experience_reuse/run.py --task cues --model hy3
python examples/experience_reuse/run.py --task interfaces --model glm_5_3_flash
python examples/experience_reuse/run.py --task path --market sp500 --model doubao_pro
python examples/reasoning/run.py --task evidence --model hy3 --thinking enabled
python examples/reasoning/run.py --task generated --model hy3 --thinking disabled
~~~

| Task | What varies | What stays fixed |
| --- | --- | --- |
| `feedback` | Absolute or relative feedback crossed with a risk penalty of 0 or 3 in the four cells A0, R0, A3 and R3 | Opening portfolio, market snapshot and settlement |
| `references` | Absolute return and four alternative contribution labels for GLM | Target and two independent draws per condition |
| `generated` | Full, shuffled, state-masked and explicit-rule inputs | Evaluation families, hidden rules and payoffs |
| `evidence` | Evidence direction crossed with candidate layout | Payoffs and canonical choice identities |
| `cues` | Presentation cues | Candidate mapping and economic actions |
| `interfaces` | Menu choice or direct portfolio weights, each with and without memory | Same GLM state and constraints, a separate baseline for each interface |
| `path` | Full reuse and four comparison policies, including an ex post oracle | One complete market calendar per draw |
| Reasoning | Enabled and disabled on both generated and evidence tasks for HY3 and Doubao | Task, family or date, condition and draw |

Fresh settlement for feedback, references, interfaces and paths requires local prices. The path command takes a complete market and cannot be truncated. The oracle uses future payoffs only for evaluation. All interventions with fixed inputs start from the released states. They do not automatically substitute newly generated rolling histories.

See [controlled settings](../configs/controlled.yaml), [controlled prompts](../experience_mirage/controlled/prompts.py), [reuse settings](../configs/reuse.yaml) and [selection code](../experience_mirage/applicability/). The public commands send requests through user-configured endpoints. The original providers, queue timing and recovery history cannot be reconstructed by rerunning a model name. Preserve failures and incomplete pairs when reporting new results. The offline commands always read the archived study and leave new trials separate.
