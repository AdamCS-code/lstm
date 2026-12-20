"""A single vanilla LSTM cell, with explicit forward and backward passes."""

import numpy as np

from .activations import sigmoid


class LSTMCell:
    """One LSTM step. Parameters use gate order (i, f, g, o)."""

    def __init__(self, input_size: int, hidden_size: int, seed: int = 0):
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("input_size and hidden_size must be positive")
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(input_size + hidden_size)
        self.Wx = rng.normal(0.0, scale, (input_size, 4 * hidden_size))
        self.Wh = rng.normal(0.0, scale, (hidden_size, 4 * hidden_size))
        self.b = np.zeros(4 * hidden_size, dtype=np.float64)
        self.b[hidden_size : 2 * hidden_size] = 1.0

    def forward(self, x, h_prev, c_prev):
        """Compute one step and return ``(h, c, cache)``.

        Expected shapes:
          x:      (batch, input_size)
          h_prev: (batch, hidden_size)
          c_prev: (batch, hidden_size)
          h, c:   (batch, hidden_size)

        Work through these steps, keeping the gate order exactly (i, f, g, o):

        1. Check that all three inputs are rank-2 arrays, have the same batch
           dimension, and that their feature dimensions match this cell.
           Raise ValueError if any check fails.
        2. Compute one affine result for all gates:
               z = x @ Wx + h_prev @ Wh + b
           Its shape is (batch, 4 * hidden_size).
        3. Split z along its feature axis into four equally sized arrays:
           z_i, z_f, z_g, z_o. Each has shape (batch, hidden_size).
        4. Apply sigmoid to z_i, z_f, and z_o. Apply tanh to z_g. Call the
           resulting arrays i, f, g, and o respectively.
        5. Update the memory (cell) state:
               c = f * c_prev + i * g
           Here * is elementwise multiplication, not matrix multiplication.
        6. Compute the exposed hidden state:
               h = o * tanh(c)
        7. Build a cache containing the values needed to differentiate this
           step later: x, h_prev, c_prev, i, f, g, o, and c. You may use a
           tuple or a dictionary, but use the same format in backward().

        Return h, c, and that cache. Avoid modifying the input arrays in place.
        """
        if (
            not all(isinstance(a, np.ndarray) and a.ndim == 2 for a in (x, h_prev, c_prev))
            or x.shape[0] != h_prev.shape[0]
            or x.shape[0] != c_prev.shape[0]
            or x.shape[1] != self.input_size
            or h_prev.shape[1] != self.hidden_size
            or c_prev.shape[1] != self.hidden_size
        ):
            raise ValueError("inputs must be rank-2 arrays with matching batch and feature dimensions")

        z = x @ self.Wx + h_prev @ self.Wh + self.b
        z_i, z_f, z_g, z_o = np.split(z, 4, axis=1)
        i = sigmoid(z_i)
        f = sigmoid(z_f)
        g = np.tanh(z_g)
        o = sigmoid(z_o)
        c = f * c_prev + i * g
        h = o * np.tanh(c)
        cache = (x, h_prev, c_prev, i, f, g, o, c)
        return h, c, cache

    def backward(self, dh, dc, cache):
        """Return (dx, dh_prev, dc_prev, grads) for one step."""
        x, h_prev, c_prev, i, f, g, o, c = cache
        tanh_c = np.tanh(c)
        dc_total = dc + dh * o * (1.0 - tanh_c * tanh_c)

        di = dc_total * g * i * (1.0 - i)
        df = dc_total * c_prev * f * (1.0 - f)
        dg = dc_total * i * (1.0 - g * g)
        do = dh * tanh_c * o * (1.0 - o)
        dz = np.concatenate((di, df, dg, do), axis=1)

        dx = dz @ self.Wx.T
        dh_prev = dz @ self.Wh.T
        dc_prev = dc_total * f
        grads = {"Wx": x.T @ dz, "Wh": h_prev.T @ dz, "b": dz.sum(axis=0)}
        return dx, dh_prev, dc_prev, grads
