"""
Utilities for physics-informed neural networks (PINNs).

The core trick behind a PINN: since the network's output is a differentiable
function of its input (computed via standard autograd), we can take exact
derivatives of the network's prediction with respect to its input and plug
them straight into a governing differential equation. The loss becomes "how
well does the equation balance?" rather than "how close to labeled data?".
"""

import torch


def nth_derivative(y: torch.Tensor, x: torch.Tensor, n: int) -> torch.Tensor:
    """Compute the n-th derivative of y with respect to x using autograd.

    Both y and x must be part of the same computational graph (i.e. y must
    have been produced by passing x, with requires_grad=True, through the
    network).

    Args:
        y: network output, shape (N, 1)
        x: network input the derivative is taken with respect to, shape (N, 1),
           must have requires_grad=True
        n: order of derivative (1 = first derivative, 2 = second, ...)

    Returns:
        Tensor of shape (N, 1): the n-th derivative dy^n/dx^n at each point.
    """
    dy_dx = y
    for _ in range(n):
        dy_dx = torch.autograd.grad(
            dy_dx,
            x,
            grad_outputs=torch.ones_like(dy_dx),
            create_graph=True,
            retain_graph=True,
        )[0]
    return dy_dx
