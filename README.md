# OPT_2025_OPLoRA

This repository contains the code for the OPT2025 workshop paper:
["Faster Than SVD, Smarter Than SGD: The OPLoRA Alternating Update"](https://arxiv.org/abs/2509.19977).

OPLoRA is a memory-efficient optimizer that improves LoRA by using alternating least squares updates to closely match SVDLoRA performance without forming full matrices. It supports momentum and preconditioning, and achieves SVDLoRA-level results across several benchmarks with much lower memory usage.

## Project Structure

- `src/`: Main source code
  - `basic_trainer.py`: Training loop and utilities
  - `linear_dataset.py`: Dataset utilities for linear tasks
  - `models.py`: Model definitions (linear, LeNet5, etc.)
  - `run.py`, `run_glue.py`: Main scripts for running experiments
  - `svdlora_for_glue.py`: SVDLoRA implementation for GLUE tasks
  - `utils.py`: Helper functions
  - `oplora/`: OPLoRA optimizer and utilities
  - `conf/`: Hydra configuration files for experiments
- `scripts/`: Shell scripts to reproduce experiments

## Installation

1. Clone the repository:
  ```sh
  git clone https://github.com/zeligism/OPT_2025_OPLoRA.git
  cd OPT_2025_OPLoRA
  ```
2. (Recommended) Create and activate a virtual environment:
  ```sh
  python3 -m venv .venv
  source .venv/bin/activate
  ```
3. Install dependencies:
  ```sh
  pip install -r requirements.txt
  ```

## Running Experiments

Use the provided shell scripts in `scripts/` to run experiments. For example:
```sh
bash scripts/run_compare_methods_linear_deterministic.sh
```

## Notebooks

The jupyter notebooks `src/plot*.ipynb` are for result visualization.
Run them after running the experiments.

## Citation

If you use this code, please cite our arxiv paper:
```
@misc{almansoori2025fastersvdsmartersgd,
      title={Faster Than SVD, Smarter Than SGD: The OPLoRA Alternating Update}, 
      author={
        Abdulla Jasem Almansoori
        and Maria Ivanova
        and Andrey Veprikov
        and Aleksandr Beznosikov
        and Samuel Horváth
        and Martin Takáč
      },
      year={2025},
      eprint={2509.19977},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2509.19977}, 
}
```