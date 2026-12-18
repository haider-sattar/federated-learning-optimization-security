# Federated Learning: Optimization and Robust Aggregation

An experimental federated learning project using
Flower and PyTorch to investigate distributed model
training, data heterogeneity, client drift and
robust aggregation.

## Technologies

- Python
- PyTorch
- Flower
- NumPy
- Matplotlib
- FashionMNIST
- Linux

## Project Structure

### 01 - Federated Learning Baseline

- Manual FedAvg aggregation
- Flower ClientApp and ServerApp
- Client sampling and orchestration
- Dirichlet-based data partitioning
- Distributed CNN training
- Experimental evaluation

### 02 - Heterogeneity and Optimization

- IID and non-IID data distributions
- FedAvg, FedProx and SCAFFOLD
- Client drift and convergence analysis
- Persistent client state
- Automated experiments

### 03 - Robust Aggregation and Security

- Simulated data and model poisoning
- FedMedian and Krum aggregation
- Evaluation under malicious client participation
- Analysis of aggregation robustness

## Preliminary Results

Experiments were conducted using up to 50 simulated
clients on FashionMNIST.

Final recorded evaluation accuracy:

| Dirichlet alpha | FedAvg | FedProx | SCAFFOLD |
|-----------------|--------|---------|----------|
| 100             | 83.73% | 83.36%  | 83.32%   |
| 1               | 83.88% | 82.71%  | 83.02%   |
| 0.01            | 69.24% | 72.74%  | 9.99%    |

FedProx performed better than FedAvg under extreme
data heterogeneity in the recorded experiments.

SCAFFOLD and some robust aggregation experiments
require further investigation.

## Limitations

- Experiments use simulated federated clients.
- Results are preliminary and require further
  reproducibility checks.
- Robust aggregation implementations require
  additional validation.
- Hierarchical aggregation and dynamic edge
  topologies remain potential extensions.

## Acknowledgements

Developed as part of the Distributed and Federated
Learning practical coursework in the AI4CI Master's
programme at Cnam.

Lab authors:
Ahmad Dabaja, Caina Figueiredo Pereira and
Rachid Elazouzi.

The project builds on the official Flower PyTorch
quickstart template.
