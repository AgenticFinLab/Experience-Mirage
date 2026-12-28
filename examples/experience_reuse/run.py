"""Run the experience reuse experiment conditions."""

from experience_mirage.controlled.experiment import main

if __name__ == "__main__":
    main(["path", "cues", "interfaces"], reasoning=False)
