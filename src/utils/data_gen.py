"""
Synthetic data generators for early-phase ML experiments.

Starting with textbook-analytical relationships (rather than real FEA data)
lets you validate that a model architecture and training loop work correctly
before introducing the noise/expense of real simulation data.
"""

import numpy as np


def cantilever_beam_deflection(F, L, E, I):
    """Analytical tip deflection of a cantilever beam with a point load
    at the free end.

    delta = F * L^3 / (3 * E * I)

    Args:
        F: point load at free end (N)
        L: beam length (m)
        E: Young's modulus (Pa)
        I: second moment of area (m^4)

    Returns:
        Tip deflection (m), same shape as inputs.
    """
    return (F * L**3) / (3 * E * I)


def generate_beam_dataset(n_samples: int = 2000, seed: int = 42):
    """Generate a synthetic dataset of (F, L, E, I) -> deflection.

    Ranges are chosen to be roughly representative of a small aluminum
    cantilever beam. Adjust to match your actual FYP structure of interest.

    Returns:
        X: (n_samples, 4) array of [F, L, E, I]
        y: (n_samples, 1) array of deflection
    """
    rng = np.random.default_rng(seed)

    F = rng.uniform(10, 1000, n_samples)          # N
    L = rng.uniform(0.1, 2.0, n_samples)          # m
    E = rng.uniform(60e9, 80e9, n_samples)        # Pa (~aluminum range)
    I = rng.uniform(1e-8, 1e-6, n_samples)        # m^4

    deflection = cantilever_beam_deflection(F, L, E, I)

    X = np.column_stack([F, L, E, I])
    y = deflection.reshape(-1, 1)
    return X, y


if __name__ == "__main__":
    X, y = generate_beam_dataset(10)
    print("X sample:\n", X[:3])
    print("y sample:\n", y[:3])
