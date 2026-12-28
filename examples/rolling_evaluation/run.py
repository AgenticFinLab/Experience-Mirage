"""Run one model, market, method and feedback condition."""

import argparse

from experience_mirage.config.base import load_settings
from experience_mirage.rolling.experiment import account

if __name__ == "__main__":
    settings = load_settings("rolling")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=settings["datasets"], required=True)
    parser.add_argument("--model", choices=set(settings["models"]) - {"embedding"}, required=True)
    parser.add_argument("--method", choices=settings["method_contracts"], required=True)
    parser.add_argument("--feedback", choices=("outcome", "attribution"), required=True)
    parser.add_argument("--implementation", choices=("adapted", "full"), default="adapted")
    parser.add_argument("--months", type=int, default=48)
    parser.add_argument("--draw", type=int, default=1)
    parser.add_argument("--backend", choices=("mock", "real"), default="mock")
    parser.add_argument(
        "--selector", choices=("authentic", "shuffled", "budget"), default="authentic"
    )
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    if bool(args.start) != bool(args.end):
        parser.error("Set both start and exclusive end for a different window.")
    account(**vars(args))
