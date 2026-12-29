# Reproducing the paper

After [installation](installation.md), run these commands at the repository root.

~~~bash
python examples/reproduction/reproduce_tables.py
python examples/reproduction/reproduce_figures.py
~~~

Both commands operate on the archived study in [results](../results/). No API key, price feed or private repository is required. The [experiment guide](experiments.md) describes the separate runs for collecting new decisions.

## Tables and numerical checks

The first command writes analyses as CSV files and 25 LaTeX inputs under `outputs/tables/`. The names below omit the `.tex` extension. [Evaluation code](../experience_mirage/evaluation/base.py) computes the summaries. [Table code](../experience_mirage/evaluation/tables.py) fills the [layouts](../experience_mirage/evaluation/layouts/) in manuscript order. The layouts carry the column headings, captions and formatting. The two wide feedback tables use the LaTeX package `adjustbox`. The command does not compile LaTeX.

| Analysis and source | What to check | Table files |
| --- | --- | --- |
| [Historical trades](../results/attribution/) | 6,288 policy and 13,536 agent trade–reference records, sign changes, top-set overlap and eligibility. See `policies.csv`, `agents.csv` and their changes and rankings. | `reference-strategies`, `agent-reference-strategies`, `matched-reference-labels` |
| [Main rolling panel](../results/formation/accounts.json) | In `rolling.csv`, keep the 36 primary and 18 mixed comparisons separate. A paired difference is attribution minus outcome in percentage points. | `feedback_table`, `rolling-hy3`, `rolling-glm-5-3-flash`, `rolling-doubao-pro` |
| [Controlled decisions](../results/controlled/) | 5,184 scored decisions. The 171 rows of `controlled.csv` use paired dates or generated families and 5,000 bootstrap repetitions. Accuracy requires both the correct candidate and action. | `reference-subtraction`, `feedback-factorial`, `learnable-applicability` |
| [Fixed states](../results/formation/fixed/) | 72 states × 5 labels × 2 draws. Compute contrasts from 288 matched state–reference rows. The coverage file records the first attempts and 101 repairs. | `fixed-state-feedback` |
| [Additional GLM runs](../results/formation/repetitions/) | 11 new adapted pairs and 6 matched comparisons with full implementations. The CSVs distinguish first attempts, effective outcomes and sensitivity to token limits. | `feedback-reruns`, `memory-implementations-feedback` |
| [Temporal accounts](../results/formation/temporal_accounts.json) and [crossed cases](../results/reuse/supplementary.json) | Recompute authentic minus shuffled retrieval using the earlier window, with 45 accounts including budget controls. Show the archived actions and failures for the crossed cases. | `temporal_table`, `formation-grid` |
| [Reuse](../results/reuse/) | Pair menu and direct-weight decisions against their own controls. Compute the offline contrasts by target month. Read final settled wealth for 18 paths across three models, three markets and two draws. | `reuse-interface`, `offline_table`, `applicability-paths` |
| [Cue and choice analyses](../results/reuse/) | Recompute choice changes from 432 paired units in `cue_changes.csv`. The paper tables use the archived block intervals, transition summaries and selection counts. | `cue-metric-intervals`, `response_tables`, `selection-outcomes` |
| [Reasoning](../results/reasoning/) | Check counts, utility and regret by mode in `reasoning.csv`. The four detailed tables use the archived paired estimates and transitions. | `thinking-choice-transitions`, `thinking-market-responses`, `thinking-market-value`, `thinking-response-summary` |

A basis point (bp) is 0.0001 in fractional return. A percentage point (pp) is 0.01. A local utility difference holds the initial portfolio fixed. Wealth differences include path dependence. Never pool repetitions or alternatives from one date as independent markets.

### Additional robustness experiments

The release includes the supplementary experiments conducted during review. In addition to the fixed states, rolling repetitions, full implementations and interface comparison above, `fees_and_thresholds.csv` reprices the same actions on the cost and materiality grid. `by_method.csv` breaks out eligibility and failure holds under the main setting. The [inverse-volatility analysis](../results/attribution/inverse_volatility/) retains the matched reference diagnostics. [Paired target records](../results/formation/fixed/fixed_targets.csv) and [token sensitivity](../results/formation/repetitions/token_sensitivity.csv) allow readers to inspect how recovery affected the estimates.

## Figures

The second command writes PDFs to `outputs/figures/`. The overview is the supplied artwork. The other figures are rendered from the released plot data, including saved statistical summaries and selected case text. Figure generation is independent of a fresh model run. Fonts and PDF metadata can vary across systems.

| Figure | PDF stem | Subject |
| --- | --- | --- |
| 1 | `financial-memory-gaps` | Overview |
| 2 | `historical-trade-rankings` | Rankings under alternative references |
| 3 | `feedback-return-effects` | Paired return differences |
| 4 | `experience-mirage-case` | Trade and reuse example |
| 5 | `selection-and-regret` | Cumulative returns, local utility, selection outcomes and regret |
| 6 | `reasoning-and-evidence` | Thinking modes, choice responses and the value of evidence |
| 7 | `historical-audits` | Historical trade comparisons |
| 8 | `formation-reuse-feedback` | Crossed feedback cases |
| 9 | `temporal-retrieval-feedback` | Earlier retrieval window |
| 10 | `draws-and-failures` | Return differences across draws, choice shares and invalid responses |
| 11–13 | `cue-hy3`, `cue-doubao_pro`, `cue-glm_5_3_flash` | Model-specific cue responses |
| 14 | `cue-choice-changes` | Choice transitions |
| 15 | `gap-cases` | Individual cases |

To redraw the supplied overview with Comic Sans MS installed, run `python -m experience_mirage.visualization.overview`. Its two examples are illustrative. Figures 3, 5 and 6 use the released controlled decisions, paired portfolio paths, selection outcomes and reasoning records. Figure 10 pools settled choices from both draws in the [selection paths](../results/reuse/paths/). The [invalid counts](../results/figures/supplementary.json) are subtracted from executed ignore counts to separate invalid responses from valid ignore choices.

See [plot inputs](../results/figures/) and [rendering code](../experience_mirage/visualization/). The source data for each analysis are read locally. The release excludes raw vendor price panels, credentials, service logs and private review correspondence.
