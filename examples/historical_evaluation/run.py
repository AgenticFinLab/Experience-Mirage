"""Reprice the recorded trades across cost and materiality settings."""

from experience_mirage.evaluation.base import TABLES, historical

if __name__ == "__main__":
    TABLES.mkdir(exist_ok=True, parents=True)
    historical()
