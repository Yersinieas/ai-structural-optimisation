"""
Simple feedforward neural network for regression tasks.

Used as the baseline architecture across surrogate-modeling and PINN
experiments in this project. Keep it minimal — swap in more complex
architectures (e.g. with skip connections, Fourier features) as later
phases of the roadmap require them.
"""

import torch
import torch.nn as nn


class SimpleNN(nn.Module):
    """A configurable multi-layer perceptron.

    Args:
        in_features: number of input variables (e.g. load, length, E, I)
        out_features: number of output variables (e.g. deflection)
        hidden_layers: list of hidden layer widths, e.g. [64, 64, 32]
        activation: activation function class (default nn.Tanh, which tends
            to work well for smooth physical relationships; nn.ReLU is a
            reasonable alternative)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_layers: list[int] | None = None,
        activation: type[nn.Module] = nn.Tanh,
    ):
        super().__init__()
        hidden_layers = hidden_layers or [64, 64]

        layers: list[nn.Module] = []
        prev_size = in_features
        for width in hidden_layers:
            layers.append(nn.Linear(prev_size, width))
            layers.append(activation())
            prev_size = width
        layers.append(nn.Linear(prev_size, out_features))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


if __name__ == "__main__":
    # Quick smoke test
    model = SimpleNN(in_features=3, out_features=1, hidden_layers=[64, 64])
    x = torch.rand(5, 3)
    y = model(x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)
    print(model)
