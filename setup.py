from setuptools import setup, find_packages
import os

# Read README if available
long_description = ""
if os.path.exists("README.md"):
    with open("README.md", encoding="utf-8") as f:
        long_description = f.read()

setup(
    name="hybrid-ar-diffusion",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        # Core ML frameworks
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "accelerate>=0.27.0",
        "datasets>=2.16.0",
        "trl>=0.9.0",
        # Data processing
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        # Utilities
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        # Math evaluation
        "sympy>=1.12",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.0.0",
        ],
        "eval": [
            "evalplus>=0.2.0",
        ],
        "training": [
            "wandb>=0.16.0",
            "peft>=0.7.0",
            "bitsandbytes>=0.42.0",
        ],
        "sandbox": [
            # For sandbox_mode="restricted"
            "RestrictedPython>=6.0",
        ],
        "all": [
            # Combines all extras
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "mypy>=1.0.0",
            "evalplus>=0.2.0",
            "wandb>=0.16.0",
            "peft>=0.7.0",
            "bitsandbytes>=0.42.0",
            "RestrictedPython>=6.0",
        ],
    },
    author="Hybrid AR-Diffusion Team",
    description="Hybrid AR-Diffusion LLM with Backtracking and Self-Refinement",
    long_description=long_description,
    long_description_content_type="text/markdown",
)
