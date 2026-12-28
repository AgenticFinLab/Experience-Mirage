"""Render the fourteen empirical and case figures and include the overview."""

from shutil import copyfile

import matplotlib as mpl

from experience_mirage.config.base import OUTPUT, ROOT
from experience_mirage.visualization import (
    cases,
    evidence,
    feedback,
    historical_rankings,
    main_comparisons,
    paired_trade,
    reasoning,
    selection,
    supplementary,
)

if __name__ == "__main__":
    figures = OUTPUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    copyfile(ROOT / "docs/figures/financial-memory-gaps.pdf", figures / "financial-memory-gaps.pdf")
    for plate in (historical_rankings, paired_trade, evidence, supplementary, cases):
        with mpl.rc_context():
            plate.main()
    with mpl.rc_context(main_comparisons.STYLE):
        for plate in (feedback, selection, reasoning):
            plate.main()
    print(f"Figures written to {figures}")
