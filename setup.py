"""Editable research installation. Local input tables live at the repository root."""

import re
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def text(name):
    return (ROOT / name).read_text(encoding="utf8").strip()


def get_version():
    return re.search(
        r'^__version__ = "([^"]+)"', text("experience_mirage/__init__.py"), re.MULTILINE
    ).group(1)


setup(
    name="experience-mirage",
    version=get_version(),
    author="Yuxuan Zhao, Sijia Chen",
    author_email="sijiachen@hkust-gz.edu.cn",
    description=text("description.txt"),
    long_description=text("README.md"),
    long_description_content_type="text/markdown",
    url="https://github.com/AgenticFinLab/Experience-Mirage",
    license="Apache-2.0",
    keywords="financial agents, experience, memory, portfolio evaluation",
    packages=find_packages(include=["experience_mirage", "experience_mirage.*"]),
    python_requires=">=3.11",
    install_requires=text("requirements.txt").splitlines(),
    extras_require={
        "tests": ["pytest>=8"],
        "inference": ["openai>=1.50", "python-dotenv>=1"],
        "mem0": ["mem0ai==0.1.93", "qdrant-client==1.20.0"],
        "finmem": ["faiss-cpu", "sortedcontainers"],
    },
    package_data={
        "experience_mirage.evaluation": ["layouts/*.tex"],
        "experience_mirage.applicability": ["*.txt"],
    },
)
