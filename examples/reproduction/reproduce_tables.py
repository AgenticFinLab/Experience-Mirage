"""Run the published paired analyses without contacting an inference service."""

from experience_mirage.evaluation.base import TABLES, reproduce

if __name__ == "__main__":
    reproduce()
    print(f"Tables written to {TABLES}")
