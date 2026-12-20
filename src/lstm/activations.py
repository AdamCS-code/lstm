"""Numerically stable activation functions for the LSTM challenge."""

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Return the elementwise logistic sigmoid without overflow."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr)

    neg = x_arr < 0
    if np.any(neg):
        exp_x = np.exp(x_arr[neg])
        out[neg] = exp_x / (1.0 + exp_x)

    if np.any(~neg):
        out[~neg] = 1.0 / (1.0 + np.exp(-x_arr[~neg]))

    return out


def sigmoid_derivative_from_output(y: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid, given its already-computed output."""
    return y * (1 - y)
