"""Finite-difference checks: independent numerical verification of BPTT."""
import numpy as np

from lstm.model import LSTM


def _loss(model, x, upstream):
    hs, _, _ = model.forward(x)
    return float(np.sum(hs * upstream))


def test_parameter_gradients_match_finite_differences():
    model = LSTM(2, 2, seed=11)
    x = np.array([[[0.2, -0.1], [0.4, 0.3]]], dtype=np.float64)
    upstream = np.array([[[0.5, -0.7], [0.2, 0.6]]])
    hs, _, cache = model.forward(x)
    _, _, _, grads = model.backward(upstream, cache)
    eps = 1e-6
    for name in ("Wx", "Wh", "b"):
        param = getattr(model.cell, name)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + eps
            plus = _loss(model, x, upstream)
            param[index] = original - eps
            minus = _loss(model, x, upstream)
            param[index] = original
            numeric = (plus - minus) / (2 * eps)
            np.testing.assert_allclose(grads[name][index], numeric, rtol=2e-4, atol=2e-6)
