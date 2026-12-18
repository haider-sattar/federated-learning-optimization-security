# Federated Learning: Optimization and Robust Aggregation

An experimental federated learning project developed using
Flower and PyTorch to investigate distributed model training,
data heterogeneity, client drift, optimization strategies,
and robustness against adversarial client behavior.

Developed during my Master's in Artificial Intelligence for
Connected Industries (AI4CI) at Cnam, Paris.

## Overview

The project consists of three progressive experimental studies:

1. Federated learning fundamentals and manual aggregation.
2. Optimization under heterogeneous client data distributions.
3. Robust aggregation and federated learning security.

## Technical Stack

- Python
- PyTorch 2.8.0
- Torchvision 0.23.0
- Flower
- NumPy
- Matplotlib
- FashionMNIST
- Linux / WSL

## Implemented Methods

| Method | Purpose |
|--------|---------|
| FedAvg | Weighted model aggregation |
| FedSGD | Federated gradient-based optimization |
| FedProx | Mitigation of client drift through regularization |
| SCAFFOLD | Client drift correction using control variates |
| FedMedian | Coordinate-wise robust aggregation |
| Krum | Distance-based robust aggregation |

## Repository Structure

- `01-federated-learning-baseline/`: Manual FedAvg,
  client sampling, distributed training and baseline experiments.
- `02-heterogeneity-and-optimization/`: FedProx,
  SCAFFOLD and non-IID convergence experiments.
- `03-robust-aggregation-and-security/`: Robust aggregation
  and controlled adversarial simulations.

Each directory contains an independent Flower application,
configuration files, source code and selected experimental results.

## Installation

Clone the repository:

    git clone https://github.com/haider-sattar/federated-learning-optimization-security.git

    cd federated-learning-optimization-security

Select one of the three experimental applications.

For example, to run the baseline:

    cd 01-federated-learning-baseline/quickstart-pytorch

Create a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the dependencies:

    python -m pip install --upgrade pip
    python -m pip install -e .
    python -m pip install numpy matplotlib pandas prettytable tomli

## Running a Simulation

Generate the distributed FashionMNIST dataset:

    python generate_data.py

Run the Flower simulation:

    flwr run .

The local simulation must be configured with the same number
of simulated clients as the num-clients setting.

The generated datasets and virtual environments are excluded
from version control.

## Experimental Configuration

The experiments can be configured through the
[tool.flwr.app.config] section of pyproject.toml.

| Parameter | Default experimental setting |
|-----------|------------------------------|
| Number of clients | 50 |
| Communication rounds | 20 |
| Local epochs | 1 |
| Learning rate | 0.001 |
| Batch size | 32 |
| Training participation | 100% |
| Random seed | 42 |
| Dataset | FashionMNIST |

The configuration varies between studies.

Regenerate the distributed dataset when changing the number
of clients or Dirichlet heterogeneity parameter.

## Study 1: Federated Learning Baseline

The baseline implements manual server-side aggregation,
client sampling, local CNN training and metric collection
using Flower's ClientApp and ServerApp interfaces.

Experiments investigate:

- Number of participating clients.
- Client participation fractions.
- Statistical data heterogeneity.
- Optimizer and training algorithm selection.

## Study 2: Heterogeneity and Optimization

FedAvg, FedProx and SCAFFOLD are compared under different
levels of statistical heterogeneity.

Data heterogeneity is controlled using a Dirichlet
distribution. Lower alpha values represent more
heterogeneous client datasets.

### Recorded Experimental Results

Final federated evaluation accuracy:

| Dirichlet alpha | FedAvg | FedProx | SCAFFOLD |
|-----------------|--------|---------|----------|
| 100             | 83.73% | 83.36%  | 83.32%   |
| 1               | 83.88% | 82.71%  | 83.02%   |
| 0.01            | 69.24% | 72.74%  | 9.99%    |

FedProx achieved approximately 3.5 percentage points
higher evaluation accuracy than FedAvg under extreme
heterogeneity in these recorded experiments.

SCAFFOLD did not converge satisfactorily in the most
heterogeneous configuration. Further implementation
validation and hyperparameter analysis are required.

### Accuracy under extreme heterogeneity

![Evaluation accuracy](02-heterogeneity-and-optimization/quickstart-pytorch/results/tp2/figures/fed_eval_acc_alpha001.png)

### Evaluation loss

![Evaluation loss](02-heterogeneity-and-optimization/quickstart-pytorch/results/tp2/figures/fed_eval_loss_alpha001.png)

## Study 3: Robust Aggregation

This study investigates federated learning robustness
through controlled simulations involving adversarial clients.

The implemented aggregation methods include FedAvg,
FedMedian and Krum.

Experiments examine model performance under different
levels of malicious client participation.

### Recorded accuracy curves

![Robust aggregation results](03-robust-aggregation-and-security/quickstart-pytorch/results/tp3/figures/fed_eval_acc.png)

The initial robust aggregation results reveal convergence
and numerical stability issues, including in some benign
configurations. These results are retained for transparency
and require further experimental validation.

## Experimental Artifacts

Selected experiment outputs are included in the repository:

- JSON training histories.
- Accuracy and loss curves.
- Comparative visualizations.
- CSV results summaries.
- Experiment automation and analysis scripts.

## Limitations and Future Work

- Experiments use simulated rather than physical clients.
- Results are preliminary and have not been independently
  reproduced across multiple random seeds.
- SCAFFOLD and robust aggregation require further validation.
- Communication overhead and training latency remain to
  be systematically evaluated.
- Hierarchical federated learning and adaptive aggregation
  under dynamic client availability are potential extensions.

## Acknowledgements

Developed as part of the Distributed and Federated Learning
practical coursework in the AI4CI Master's programme at Cnam.

Academic lab authors:
Ahmad Dabaja, Caina Figueiredo Pereira and Rachid Elazouzi.

The implementation builds on the official Flower PyTorch
quickstart template. Original license files are retained.

https://flower.ai/
