"""Render the sixteen empirical and case figures and include the overview."""

from shutil import copyfile

from experience_mirage.config.base import OUTPUT, ROOT
from experience_mirage.visualization import (
    cases,
    evidence,
    historical_rankings,
    main_comparisons,
    paired_trade,
    supplementary,
)

if __name__ == "__main__":
    figures = OUTPUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    copyfile(ROOT / "docs/figures/financial-memory-gaps.pdf", figures / "financial-memory-gaps.pdf")
    for plate in (
        historical_rankings,
        main_comparisons,
        paired_trade,
        evidence,
        supplementary,
        cases,
    ):
        plate.main()
    print(f"Figures written to {figures}")
