# Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents

[![arXiv:2612.45911](https://img.shields.io/badge/arXiv-2612.45911-b31b1b)](https://arxiv.org/abs/2612.45911)
[![Homepage](https://img.shields.io/badge/Homepage-agenticfinlab.github.io%2FExperience--Mirage-blue)](https://agenticfinlab.github.io/Experience-Mirage/)

We identify an *experience mirage* in financial LLM agents: real trading experiences can provide misleading or harmful guidance. We examine this problem across two stages, as shown in Figure 1. During *memory formation*, trading outcomes can misrepresent past actions' contributions, leading agents to learn misleading lessons. During *memory reuse*, even lessons from trades that outperformed their reference may not apply to current decisions.

We evaluate six memory methods and three LLMs across three market datasets using multi-year statistical analyses and controlled interventions.

<p align="center">
  <a href="docs/figures/financial-memory-gaps.pdf">
    <img src="docs/figures/financial-memory-gaps.png" width="580" alt="An illustrative rebalance earns 10% while holding earns 15%. In a second example, repeating a previously helpful rebalance costs five percentage points.">
  </a>
</p>

<details>
<summary><strong>Figure 1.</strong> <em>Experience mirage</em>.</summary>

Genuine trading experiences can provide unreliable or harmful guidance for financial agents.

- **(a)** *Memory formation*: trading outcomes can mislead the evaluation of past actions.
- **(b)** *Memory reuse*: a trade that beat its reference may yield unsuitable guidance for a new decision.

</details>

## Key Findings

**01**&emsp;Real trading outcomes can **mislabel past actions**.&nbsp;[↗](#finding-1-evaluating-past-actions "View results for Finding 1")

**02**&emsp;Changing historical feedback changes trading advice **without consistently improving decisions**.&nbsp;[↗](#finding-2-from-historical-feedback-to-trading-advice "View results for Finding 2")

**03**&emsp;Agents **struggle to identify which experiences benefit current decisions**.&nbsp;[↗](#finding-3-judging-whether-an-experience-applies "View results for Finding 3")

**04**&emsp;Stronger reasoning can help agents **avoid harmful reuse** but also lead them to **forgo profitable actions**.&nbsp;[↗](#finding-4-does-stronger-reasoning-improve-memory-reuse "View results for Finding 4")

## Experimental Results

### Finding 1. Evaluating Past Actions

We evaluate 1,572 trades from deterministic portfolio strategies against four reference actions on the same realized market path, after costs. On PortBench, **58/93** qualifying profitable trades earn less than leaving holdings unchanged, and **16/32** losing trades earn more, as shown in Figure 2(a). Ranking the 125 eligible PortBench trades by return or contribution selects only three of the same 13 trades in the top decile, as shown in Figure 2(c).

![Among eligible PortBench trades, 58 are profitable but underperform holding. The other panels compare disagreement across references and overlap between trade rankings.](docs/figures/historical-trade-rankings.png)

<details>
<summary><strong>Figure 2.</strong> How portfolio returns and action contributions evaluate the same trades.</summary>

| Panel | Description |
| :--- | :--- |
| **(a)**&nbsp;Trade&nbsp;vs.&nbsp;hold&nbsp;returns | Of 125 eligible PortBench trades, 93 earned positive net returns. The shaded region contains the 58 profitable trades that earned less than holding the original portfolio. |
| **(b)**&nbsp;Reference&nbsp;sensitivity | Bars show the fraction of trades with opposite return and contribution signs for each reference, with date-clustered 95% intervals. Eligibility requires both absolute magnitudes to reach 50 basis points under that reference. |
| **(c)**&nbsp;Ranking&nbsp;overlap | The same 125 trades are ranked by net return and by contribution relative to holding. Each curve gives the fraction shared by the two highest- or lowest-ranked lists as their size increases from 5% to 50% of the sample, rounded up to a whole trade. At 10%, the two top lists share three of 13 trades and the bottom lists share none. The dashed line gives expected overlap for two independent random rankings. |

</details>

### Finding 2. From Historical Feedback to Trading Advice

To test the effect of changing historical feedback, we replace portfolio-outcome feedback with action contribution and compare subsequent returns. The reference here is a neutral mean–variance allocation.

As panels (a)–(c) of Figure 3 show, contribution-based feedback raises returns in **18/36** cases, with a mean difference of +0.85 percentage points (pp) and a range from −35.66 to +40.01 pp. FinMem improves in 7/9 settings, Reflexion in 5/9, and Mem0 and AgeMem in 3/9 each.

![Paired returns under the two feedback rules from 2022 to 2025, followed by monthly return differences when both decisions start from the same holdings.](docs/figures/feedback-return-effects.png)

<details>
<summary><strong>Figure 3.</strong> How historical feedback affects net returns.</summary>

| Panel | Description |
| :--- | :--- |
| **(a)**&nbsp;PortBench&nbsp;·&nbsp;rolling<br>**(b)**&nbsp;SP500&nbsp;·&nbsp;rolling<br>**(c)**&nbsp;FF49&nbsp;·&nbsp;rolling | Each line connects cumulative returns under outcome and contribution feedback over 2022–2025. Counts show how often contribution feedback improves returns across nine settings per method. |
| **(d)**&nbsp;PortBench&nbsp;·&nbsp;fixed&nbsp;holdings<br>**(e)**&nbsp;SP500&nbsp;·&nbsp;fixed&nbsp;holdings<br>**(f)**&nbsp;FF49&nbsp;·&nbsp;fixed&nbsp;holdings | With holdings fixed and no risk penalty, each dot gives the one-month return difference between reference-subtracted and absolute feedback, averaged over two draws. Diamonds and labels give the mean over 24 months. |

Both experiments use a neutral mean–variance reference.

</details>

#### Case Study

A January 2022 action receives negative absolute feedback but positive contribution relative to the neutral allocation. With negative feedback, GLM warns about momentum in sideways markets. With positive contribution, it endorses momentum with volatility screening, noting limited evidence. In the same April 2022 state, this advice accompanies greater NVDA and ETH exposure, whose subsequent declines lower mean monthly net return from **−5.67%** to **−14.34%**, as shown in Figure 4.

<p align="center">
  <img src="docs/figures/experience-mirage-case.png" width="700" alt="After the same January trade, GLM warns against momentum under absolute feedback and favors it under contribution feedback. The April portfolios differ in their exposure to NVDA and ETH.">
</p>

<details>
<summary><strong>Figure 4.</strong> Two lessons GLM drew from the same January trade on PortBench.</summary>

The notebooks paraphrase GLM's advice after absolute feedback (blue) and feedback relative to the neutral mean–variance allocation (orange). In April, the second portfolio held 10% each in NVDA and ETH. Both assets fell, and that portfolio lost 8.67 percentage points more. Weights and net returns average two draws from identical starting holdings.

</details>

### Finding 3. Judging Whether an Experience Applies

At each eligible month, the agent receives up to six mature candidates, current state and holdings, and up to twelve settled examples of past memory reuse, termed historical transfer examples. It chooses a candidate to *apply* or *invert*, or selects *ignore*.

With full information, agents outperform no memory in only **5/9** settings (55.6%) and the credit-only rule in **4/9**, as shown in panels (a) and (b) of Figure 5. No LLM outperforms no memory on all three datasets.

![Cumulative returns and local utility from memory selection, with losses from harmful reuse and gains missed when a better choice was available.](docs/figures/selection-and-regret.png)

<details>
<summary><strong>Figure 5.</strong> Returns and regret from memory selection.</summary>

| Panel | Description |
| :--- | :--- |
| **(a)**&nbsp;Full&nbsp;−&nbsp;no&nbsp;memory<br>**(b)**&nbsp;Full&nbsp;−&nbsp;credit&nbsp;only | Cumulative return differences between full information and each control, averaged over two draws along each policy's own holdings path. |
| **(c)**&nbsp;Local&nbsp;utility&nbsp;differences | Local utility differences from common holdings relative to shuffled transfer outcomes and masked state. |
| **(d)**&nbsp;Selection&nbsp;outcomes | Each row shows 48 decisions under the original cue display. Hatching marks harmful reuse or ignore when a profitable alternative existed. |
| **(e)**&nbsp;Regret&nbsp;components | Losses below ignore and forgone gains sum to mean regret. |
| **(f)**&nbsp;Regret&nbsp;distribution | Each curve gives the share of 144 decisions per market above each regret threshold. Dots mark medians. |

</details>

### Finding 4. Does Stronger Reasoning Improve Memory Reuse?

We compare Hy3 and Doubao's thinking modes under original evidence with fixed holdings and candidates. Holding original evidence fixed and changing only thinking, Hy3 gains 60.08 bp per month on SP500 but loses 40.00 bp on FF49. Both directions remain after multiplicity adjustment. Doubao's thinking effects are smaller and uncertain in all three markets.

On SP500, **18/22** Hy3 switches to ignore avoid losses, whereas **28/36** switches on FF49 discard beneficial actions.

![Hy3 switches to ignore, changes in utility with thinking enabled, and responses to original and sign-reversed transfer evidence.](docs/figures/reasoning-and-evidence.png)

<details>
<summary><strong>Figure 6.</strong> Effects of thinking and transfer evidence.</summary>

(a)–(c) We compare Hy3 with thinking on and off under original evidence.

| Panel | Description |
| :--- | :--- |
| **(a)**&nbsp;Switches&nbsp;to&nbsp;ignore | Bars show losses avoided and gains forgone by switching to ignore, averaged over all 96 pairs per market. Squares mark the net contribution. |
| **(b)**&nbsp;Avoided&nbsp;losses&nbsp;/&nbsp;switches | Each dot shows one switch. Counts give losses avoided out of all switches. |
| **(c)**&nbsp;Thinking&nbsp;on&nbsp;−&nbsp;off | Running mean utility change across all choices. |
| **(d)**&nbsp;Choice&nbsp;response | With thinking enabled, response indices adjust for identical-prompt disagreement. |
| **(e)**&nbsp;Original&nbsp;−&nbsp;reversed&nbsp;evidence | Original minus sign-reversed evidence, averaged over two displays and two repeats per month. Bars span the middle half of 24 monthly differences. |
| **(f)**&nbsp;Net&nbsp;utility&nbsp;difference | Evidence response and mean utility difference for each model and market. |

</details>

## Code and experimental data

| Experiment | Released records | Resources |
| :--- | :--- | :--- |
| Historical attribution | 6,288 policy and 13,536 agent trade–reference pairs | [Code](experience_mirage/attribution/) · [Data](results/attribution/) |
| Memory formation | Rolling accounts and 72 fixed portfolio states | [Code](experience_mirage/memory/) · [Data](results/formation/) |
| Memory reuse | Candidate experiences, choices and 18 portfolio paths | [Code](experience_mirage/applicability/) · [Data](results/reuse/) |
| Controlled experiments | 5,184 scored decisions | [Code](experience_mirage/controlled/) · [Data](results/controlled/) |
| Reasoning | 4,608 decisions across Hy3 and Doubao | [Code](examples/reasoning/run.py) · [Data](results/reasoning/) |

The [reproduction guide](docs/reproduction.md) maps the paper's figures and tables to their inputs. The [market data guide](docs/datasets.md) describes the PortBench, SP500 and FF49 panels and how to prepare the daily prices for new simulations.

## Installation

Use a virtual environment with Python 3.11 or later.

~~~bash
git clone https://github.com/AgenticFinLab/Experience-Mirage.git
cd Experience-Mirage
python -m pip install -e .
~~~

## Reproducing the results

Run both commands from the repository root. They use the [released records](results/) and require no model API keys or market data downloads.

~~~bash
python examples/reproduction/reproduce_tables.py
python examples/reproduction/reproduce_figures.py
~~~

The scripts write CSV analyses and 25 LaTeX files to `outputs/tables/` and all 15 figures to `outputs/figures/`.

## Running experiments

To compare the same trades under different reference strategies, run the [historical trade analysis](examples/historical_evaluation/run.py) on the archived trades.

~~~bash
python examples/historical_evaluation/run.py
~~~

To collect new decisions, follow the [installation guide](docs/installation.md#market-replay-and-inference) and [experiment protocols](docs/experiments.md). Live model calls require explicit opt-in and your own credentials.

- [Rolling portfolios](examples/rolling_evaluation/run.py) and [memory formation](examples/memory_formation/run.py) let you vary the feedback agents receive.
- [Experience reuse](examples/experience_reuse/run.py) and [controlled experiments](examples/controlled_experiments/run.py) let you vary the information available at decision time.
- [Reasoning experiments](examples/reasoning/run.py) compare decisions with reasoning enabled and disabled.

## Acknowledgments and license

We thank the developers of [PortBench](https://github.com/AgenticFinLab/portbench) and the memory systems used in this study. The code is released under the [Apache 2.0 license](LICENSE). See [sources and acknowledgments](docs/reference.md) for upstream implementations and data sources.

## Citation

~~~bibtex
@misc{zhao2026experiencemirage,
  title         = {Real Returns, Misleading Lessons: {Experience Mirage} in Financial {LLM} Agents},
  author        = {Zhao, Yuxuan and Chen, Sijia},
  year          = {2026},
  eprint        = {2612.45911},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.45911}
}
~~~
