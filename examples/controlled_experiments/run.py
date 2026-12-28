"""Run the controlled selection and evidence experiments."""

from experience_mirage.controlled.experiment import main

if __name__ == "__main__":
    main(["generated", "evidence"], reasoning=False)
