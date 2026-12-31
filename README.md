# Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents

[![arXiv:2612.45911](https://img.shields.io/badge/arXiv-2612.45911-b31b1b)](https://arxiv.org/abs/2612.45911)
[![Homepage](https://img.shields.io/badge/Homepage-agenticfinlab.github.io%2FExperience--Mirage-blue)](https://agenticfinlab.github.io/Experience-Mirage/)

**Can a financial agent learn the wrong lesson from a profitable trade?**

**(a) Memory formation.** Suppose an agent rebalances its portfolio and earns 10%. It remembers the trade as a success, even though keeping the original holdings would have earned 15%.

**(b) Memory reuse.** In a different example, rebalancing beat holding by five percentage points. The agent rebalances again under new market conditions and earns 5% when holding would have earned 10%.

We call this **experience mirage**. Our multi-year experiments examine both stages across six memory methods, three large language models and three market datasets.

<p align="center">
  <a href="docs/figures/financial-memory-gaps.pdf">
    <img src="docs/figures/financial-memory-gaps.png" width="580" alt="An illustrative rebalance earns 10% while holding earns 15%. In a second example, repeating a previously helpful rebalance costs five percentage points.">
  </a>
</p>

## Main findings

### Do profitable trades reflect good decisions?

Of the 93 profitable trades in our PortBench sample, **58 earned less than holding the original portfolio**. We ranked all 125 eligible trades by net return and again by how much each trade earned relative to holding. Only three trades made the top 13 in both rankings.

![Among eligible PortBench trades, 58 are profitable but underperform holding. The other panels compare disagreement across references and overlap between trade rankings.](docs/figures/historical-trade-rankings.png)

### Does measuring a trade's contribution improve future decisions?

We compared two ways of giving agents feedback on past trades. One reports the portfolio return. The other measures how much the chosen allocation contributed relative to a neutral portfolio. Using contribution-based feedback improved cumulative net returns in **18 of 36 comparisons** across four memory methods, three models and three markets. The change ranged from −35.66 to +40.01 percentage points.

![Paired returns under the two feedback rules from 2022 to 2025, followed by monthly return differences when both decisions start from the same holdings.](docs/figures/feedback-return-effects.png)

### Can agents recognize when experience is useful?

Agents could apply a lesson from a past trade, invert it or ignore it. We showed them current market conditions and the outcomes of earlier attempts to reuse memories. With this information, agents beat the no-memory baseline in **5 of 9 model–market pairs**. No model did so in all three markets.

![Cumulative returns and local utility from memory selection, with losses from harmful reuse and gains missed when a better choice was available.](docs/figures/selection-and-regret.png)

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
