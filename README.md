# Real Returns, Misleading Lessons: Experience Mirage in Financial LLM Agents

**Yuxuan Zhao** and **Sijia Chen** (corresponding author)

The Hong Kong University of Science and Technology (Guangzhou)

Contact [Sijia Chen](mailto:sijiachen@hkust-gz.edu.cn)

A portfolio can make money even when the latest rebalance earned less than leaving the holdings alone. An agent that stores the trade as a success may learn the wrong lesson. Even a trade that beat its reference can hurt the portfolio when reused. We study both problems across six memory methods, three market panels and three main language models.

[arXiv:2612.45911](https://arxiv.org/abs/2612.45911) · [Citation](#citation) · [Study overview (Figure 1)](docs/figures/financial-memory-gaps.pdf) · [Figure and table index](docs/reproduction.md) · [Experiments](docs/experiments.md) · [Data](docs/datasets.md)

## Reproduce the results

Use Python 3.11 or newer in a virtual environment. Run from a source checkout so the configuration and result files remain available.

~~~bash
git clone https://github.com/AgenticFinLab/Experience-Mirage.git
cd Experience-Mirage
python -m pip install -e .
python examples/reproduction/reproduce_tables.py
python examples/reproduction/reproduce_figures.py
~~~

Open `outputs/tables/` for CSV analyses and 25 LaTeX table files. Open `outputs/figures/` for the overview and 14 regenerated figures. This workflow is offline after installation. It needs neither model credentials nor price downloads.

## What the experiments show

![Trade returns, contributions and changes in the highest-ranked experiences](docs/figures/historical-trade-rankings.png)

- **Evaluating a trade.** Of 93 profitable trades in the eligible PortBench policy sample, 58 earned less than leaving the holdings unchanged. The choice of reference also changes the ranking of past trades.
- **Learning from feedback.** Contribution feedback improved cumulative net returns in 18 of 36 primary comparisons. We report the other 18 mixed-feedback comparisons separately.
- **Reusing experience.** A local gain compares choices from the same starting holdings. A rolling gain includes the later effects of diverging holdings, memory and trading costs.
- **Reasoning.** Switching to ignore can avoid a loss or forgo a gain. The matched thinking experiments measure both effects.

## Run new experiments

See [installation](docs/installation.md) and [protocols and commands](docs/experiments.md) for the optional model, data and upstream memory dependencies. The intervention commands enumerate their design by default. The rolling command defaults to deterministic test responses. Only opt into inference with your own credentials and budget.

| Directory | Contents |
| --- | --- |
| [experience_mirage](experience_mirage/) | Memory, portfolio, attribution, selection, interventions, evaluation and plotting code |
| [configs](configs/) | Model parameters, fixed universes, controls and statistical settings |
| [examples](examples/) | Experiment and reproduction entry points |
| [results](results/) | De-identified experiment records, derived inputs, estimates and drawing data |
| [tests](tests/) | Offline checks of assignment counts, scoring and trading semantics |

## Citation

If you use this code or the released results, please cite our paper.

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

## Acknowledgments and license

We thank the developers of PortBench and the memory systems used in this study. The project code is released under [Apache-2.0](LICENSE). [Sources and acknowledgments](docs/reference.md) identify upstream implementations, market data and third-party materials.
