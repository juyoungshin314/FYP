# Monte Carlo & Machine Learning for Ising Models

A Final Year Project exploring phase transitions in 2D and 3D Ising models using Monte Carlo simulations and machine learning techniques including PCA, Autoencoders (AE), and Variational Autoencoders (VAE).

## Overview

This repository implements computational methods to study the Ising model, a mathematical model of ferromagnetism in statistical mechanics. The project combines classical Monte Carlo simulation techniques with modern machine learning approaches to analyze phase transitions and extract order parameters.

### Key Features

- **Monte Carlo Simulations**: Metropolis-Hastings algorithm for 2D and 3D Ising models
- **Dimensionality Reduction**: PCA-based analysis to identify phase transitions
- **Deep Learning Models**: Autoencoder and VAE architectures for learning latent representations
- **Phase Transition Detection**: Automated identification of critical temperatures
- **Clustering Analysis**: K-means clustering on reduced-dimensional representations

## Repository Structure

### Simulation Scripts
- **2D_MonteCarlo.py** - Monte Carlo simulation for 2D Ising model with Metropolis algorithm
- **3D_MC.py** - 3D Ising model simulation with periodic boundary conditions

### Machine Learning Analysis
- **sklearn_pca.py** - Load spin configuration data and perform PCA
- **PCA_reconstruction.py** - Reconstruct order parameters from PCA components
- **kmeans.py** - K-means and MiniBatchKMeans clustering on PCA-reduced data

### Deep Learning Inference
- **AE_infer.py** - Inference using trained Autoencoder models
- **VAE_infer.py** - Inference using trained Variational Autoencoder for 2D systems
- **3D_VAE_infer.py** - Inference using VAE for 3D Ising configurations

### Expected Supporting Files
- **model.py** - Neural network architectures (AE, VAE)
- **datasets.py** / **MCdata.py** - Data loading utilities for spin configurations
- **config.py** - Configuration parameters (lattice size L, etc.)

## Installation

### Prerequisites
```bash
Python >= 3.7
CUDA toolkit (optional, for GPU acceleration)
```

### Dependencies
```bash
pip install numpy matplotlib scipy
pip install scikit-learn
pip install torch torchvision
pip install tqdm
```

For 3D visualization:
```bash
pip install matplotlib[3d]
```

## Usage

### Running Monte Carlo Simulations

**2D Ising Model:**
```bash
python 2D_MonteCarlo.py
```
Parameters in the script:
- `relax`: Relaxation sweeps (default: 100)
- `sweeps`: Monte Carlo sweeps (default: 2000)
- `Lattice`: Lattice size (default: 50)
- `J`: Coupling constant (default: 1)
- `H`: External magnetic field (default: 10)

**3D Ising Model:**
```bash
python 3D_MC.py
```
Simulates 3D lattices with configurable temperature ranges and Monte Carlo steps.

### PCA Analysis

```bash
python sklearn_pca.py
```
Loads spin configuration data from `.npy` files and performs PCA to identify the principal components corresponding to order parameters.

### Deep Learning Inference

**Autoencoder:**
```bash
python AE_infer.py
```

**Variational Autoencoder (2D):**
```bash
python VAE_infer.py
```

**Variational Autoencoder (3D):**
```bash
python 3D_VAE_infer.py
```

These scripts load pre-trained models and perform inference to extract latent representations and magnetization values across different temperatures.

## Methods

### Monte Carlo Simulation
- **Algorithm**: Metropolis-Hastings with single-spin flip dynamics
- **Boundary Conditions**: Periodic boundaries in all dimensions
- **Energy Calculation**: Nearest-neighbor interactions with coupling constant J
- **Temperature Scanning**: Automated sweeps across temperature ranges

### Machine Learning Approaches

**Principal Component Analysis (PCA)**
- Identifies collective modes in spin configurations
- First principal component typically corresponds to magnetization order parameter
- Enables phase transition detection without prior knowledge

**Autoencoder (AE)**
- Learns compressed representations of spin configurations
- Bottleneck layer acts as order parameter
- Trained on configurations across temperature range

**Variational Autoencoder (VAE)**
- Probabilistic encoding of spin states
- Latent space provides smooth interpolation between phases
- Captures uncertainty in phase transition region

**K-Means Clustering**
- Groups spin configurations in reduced-dimensional space
- Identifies distinct phases (ordered/disordered)
- Validates phase transition boundaries

## Data Format

Spin configuration data is stored as NumPy arrays (`.npy` files):
- **2D**: Shape `(n_samples, L, L)` where L is lattice size
- **3D**: Shape `(n_samples, L, L, L)`
- Spin values: `+1` (up) or `-1` (down)
- Filename convention: `{temperature}_{sweep}.npy`

## Physics Background

The Ising model describes interacting magnetic spins on a lattice:

```
H = -J Σ(s_i * s_j) - h Σ(s_i)
```

Where:
- `H`: Hamiltonian (total energy)
- `J`: Coupling constant (interaction strength)
- `s_i`: Spin at site i (+1 or -1)
- `h`: External magnetic field

The model exhibits a **phase transition** at critical temperature `T_c`:
- **2D Ising**: T_c ≈ 2.269 (exact solution by Onsager)
- **3D Ising**: T_c ≈ 4.511 (numerical estimates)

Below T_c, the system shows spontaneous magnetization (ferromagnetic order).
Above T_c, thermal fluctuations dominate (paramagnetic disorder).

## Project Goals

1. Simulate Ising model dynamics using Monte Carlo methods
2. Generate training datasets of spin configurations at various temperatures
3. Apply unsupervised learning to discover order parameters
4. Compare classical (PCA) vs. deep learning (AE/VAE) approaches
5. Validate ML-detected critical temperatures against known theoretical values

## Results

The machine learning models successfully:
- Identify phase transitions without prior physics knowledge
- Extract order parameters comparable to traditional magnetization measurements
- Provide smooth interpolation of states near critical temperature
- Enable efficient analysis of large-scale spin configurations

## Future Work

- Extend to other lattice models (Potts, XY, Heisenberg)
- Implement supervised learning for critical temperature prediction
- Apply to frustrated systems and disordered materials
- Real-time visualization of phase evolution

## License

This project is part of academic research. Please contact the author for usage permissions.

## Acknowledgments

Final Year Project supervised by [Supervisor Name] at [Institution Name].

## References

1. Onsager, L. (1944). Crystal statistics. I. A two-dimensional model with an order-disorder transition. Physical Review, 65(3-4), 117.
2. Mehta, P., et al. (2019). A high-bias, low-variance introduction to Machine Learning for physicists. Physics Reports, 810, 1-124.
3. Carrasquilla, J., & Melko, R. G. (2017). Machine learning phases of matter. Nature Physics, 13(5), 431-434.
