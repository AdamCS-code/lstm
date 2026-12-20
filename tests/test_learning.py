"""End-to-end challenge: learn to reproduce a one-hot input sequence."""
import numpy as np

from lstm.model import LSTM


def test_can_overfit_tiny_copy_task():
    x = np.eye(3)[[0, 1, 2, 1]][None, :, :]
    target = x.copy()
    model = LSTM(3, 3, seed=5)
    learning_rate = 1.0
    for _ in range(700):
        prediction, _, cache = model.forward(x)
        error = prediction - target
        _, _, _, grads = model.backward(2 * error / error.size, cache)
        for name in ("Wx", "Wh", "b"):
            setattr(model.cell, name, getattr(model.cell, name) - learning_rate * grads[name])
    prediction, _, _ = model.forward(x)
    assert np.mean((prediction - target) ** 2) < 0.015
