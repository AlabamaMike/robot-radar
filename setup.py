"""Setup script for Robot Radar"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="robot-radar",
    version="0.1.0",
    description="AI text detection tool using multiple statistical and linguistic heuristics",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Robot Radar Contributors",
    url="https://github.com/yourusername/robot-radar",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
    ],
    python_requires=">=3.7",
    entry_points={
        "console_scripts": [
            "robot-radar=robot_radar.__main__:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="ai-detection llm text-analysis gpt nlp",
)
