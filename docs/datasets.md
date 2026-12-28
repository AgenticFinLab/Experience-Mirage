# Market panels

The offline workflow starts from archived decisions, derived portfolio records and reported estimates. It does not require these market files. Rolling simulations, full path replays and the settlement of new fixed-state decisions require local prices. Daily price histories and credentials are excluded.

| Panel | Universe and source | Input |
| --- | --- | --- |
| PortBench | [PortBench](https://github.com/AgenticFinLab/portbench) multi-asset panel, 97 fixed instruments | Adjusted closes grouped by the six asset classes in [the manifest](../configs/markets/portbench.json) |
| SP500 | Fixed [50-stock panel](../configs/markets/sp500.json) from Yahoo Finance through yfinance | Daily adjusted closes. The panel does not track historical index membership. |
| FF49 | [49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), daily value-weighted returns | Cumulative return indices for the [49 series](../configs/markets/ff49.json). The indices are synthetic. |

## Stage local files

Use source data you are permitted to access. Start with a wide CSV with a unique ascending `date` column in ISO format and one column per series. For SP500 and FF49 omit the `yahoo_` prefix in this input. It is a PortBench storage convention. For PortBench use the exact identifiers in the manifest. Preserve the source trading calendar, including genuine missing observations. Do not forward-fill unavailable history.

~~~bash
python examples/prepare_data.py portbench /path/to/multi_asset_closes.csv
python examples/prepare_data.py sp500 /path/to/stock_closes.csv
python examples/prepare_data.py ff49 /path/to/industry_returns_percent.csv --return-percent
~~~

For FF49 use the daily value-weighted section, omit the data-library text headers and special missing codes, and convert dates from YYYYMMDD to ISO. Supply the full available pre-window history for compounding. For indices already constructed, omit `--return-percent`. An existing processed panel may also be placed in `data/<panel>/` directly. Each file is named for a manifest group and has `date` and `<asset>_close` columns. The provider derives simple returns from cutoff-bounded closes.

The helper stages 2015–2025. The main run uses 48 monthly decisions during 2022–2025, with the last unexpired contract censored. The MemHarness extension uses 2018–2021. The historical policy audit uses seven policies for PortBench during 2019–2023 and six for SP500 and FF49 during 2018–2025. The fixed universes can carry selection and survivorship effects. Vendor corrections and calendar differences can also affect a newly acquired panel. Use the released observations for comparisons to the published values.
