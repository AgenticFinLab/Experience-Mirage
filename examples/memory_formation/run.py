"""Run the memory formation experiment conditions."""

from experience_mirage.controlled.experiment import main

if __name__ == "__main__":
    main(["feedback", "references"], reasoning=False)
