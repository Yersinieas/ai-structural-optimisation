"""
Sanity checks: confirms the environment is set up correctly and the core
modules import and run without errors. Run with:

    python -m pytest tests/
    (or just: python tests/test_setup.py)
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.models.simple_nn import SimpleNN
from src.utils.data_gen import generate_beam_dataset


def test_pytorch_available():
    x = torch.rand(3, 3)
    assert x.shape == (3, 3)


def test_model_forward_pass():
    model = SimpleNN(in_features=4, out_features=1, hidden_layers=[16, 16])
    x = torch.rand(5, 4)
    y = model(x)
    assert y.shape == (5, 1)


def test_data_generation():
    X, y = generate_beam_dataset(n_samples=100)
    assert X.shape == (100, 4)
    assert y.shape == (100, 1)
    assert (y > 0).all()  # deflection should always be positive


if __name__ == "__main__":
    test_pytorch_available()
    test_model_forward_pass()
    test_data_generation()
    print("All sanity checks passed.")
    print("CUDA available:", torch.cuda.is_available())
