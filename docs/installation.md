# Installation

The release uses the editable package layout. Start in the repository root with a clean Python 3.11+ virtual environment. The offline stack was checked with Python 3.12. Numerical solvers and installed fonts can affect the final digits and drawing bounds.

~~~bash
python -m pip install -e ".[tests]"
python -m pytest -q
~~~

The tests for live intervention construction run when PortBench and inference dependencies are available. The release checks also run without them. CSV records and the LaTeX tables use UTF-8.

## Market replay and inference

Install [PortBench](https://github.com/AgenticFinLab/portbench) as a separate project. The local validation checkout was at `a83d44ea7fcc06fa82865fce04794809ec0e6c35`. This identifies the tested source tree, without asserting that all historical runs used this revision.

~~~bash
python -m pip install -e ".[inference,tests]"
python -m pip install "portbench @ git+https://github.com/AgenticFinLab/portbench.git@a83d44ea7fcc06fa82865fce04794809ec0e6c35"
~~~

For new requests, copy `.env.example` to `.env` and set the key and OpenAI-compatible base URL for each service used. The keys are read from the environment or this local file. The embedding connection is separate. Configure deployment names in `configs/rolling.yaml`. A model name alone does not ensure the provider still serves identical weights or honors the same thinking controls.

## Optional memory implementations

The adapted versions of all six methods are included. The full financial Reflexion adapter uses the same portfolio stack. Install extra dependencies only for the corresponding full mechanism. Separate environments can help isolate dependency versions.

~~~bash
python -m pip install -e ".[inference,mem0]"
~~~

The Mem0 comparison uses mem0ai 0.1.93 with ten nearest neighbors, local Qdrant and SQLite, a rolling message history and the package's fact-extraction prompt. The FinMem comparison loads the author's BrainDB and configuration directly from the pinned checkout.

~~~bash
python -m pip install -e ".[inference,finmem]"
git clone https://github.com/pipiku915/FinMem-LLM-StockTrading.git external/finmem
git -C external/finmem checkout be814aa47970de9bf2fdd6a1d5a60ae5cf361b46
~~~

The financial adapters use `text-embedding-3-small` with 1,536 dimensions for live requests. Mock embeddings exercise the control flow only. A fresh directory is required for each rolling account. Model responses and requests under `outputs/` can contain sensitive information. Keep these local.
