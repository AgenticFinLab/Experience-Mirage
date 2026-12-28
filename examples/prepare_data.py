"""Convert a user-supplied wide panel to PortBench's processed CSV layout."""

from argparse import ArgumentParser
from pathlib import Path

from experience_mirage.data.prepare import stage

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("market", choices=("portbench", "ff49", "sp500"))
    parser.add_argument("panel", type=Path)
    parser.add_argument("--return-percent", action="store_true")
    args = parser.parse_args()
    print(stage(args.market, args.panel, args.return_percent))
