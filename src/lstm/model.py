"""Batch-first LSTM sequence unrolling and backpropagation through time."""

import numpy as np

from .cell import LSTMCell


class LSTM:
    """Unroll a shared LSTMCell over the time axis."""

    def __init__(self, input_size: int, hidden_size: int, seed: int = 0):
        self.cell = LSTMCell(input_size, hidden_size, seed)
        self.hidden_size = hidden_size

    def forward(self, x, h0=None, c0=None):
        """Return (all_hidden_states, (h_last, c_last), cache)."""
        if x.ndim != 3 or x.shape[2] != self.cell.input_size:
            raise ValueError("x must have shape (batch, time, input_size)")

        batch_size, time_steps, _ = x.shape
        state_shape = (batch_size, self.hidden_size)
        h = np.zeros(state_shape) if h0 is None else h0
        c = np.zeros(state_shape) if c0 is None else c0
        if h.shape != state_shape or c.shape != state_shape:
            raise ValueError("initial states must have shape (batch, hidden_size)")

        hidden_states = np.empty((batch_size, time_steps, self.hidden_size), dtype=self.cell.Wx.dtype)
        cache = []
        cell_forward = self.cell.forward
        for t in range(time_steps):
            h, c, step_cache = cell_forward(x[:, t, :], h, c)
            hidden_states[:, t, :] = h
            cache.append(step_cache)

        return hidden_states, (h, c), cache

    def backward(self, dh_sequence, cache, dh_last=None, dc_last=None):
        """BPTT; return (dx, dh0, dc0, grads summed over time)."""
        batch_size, time_steps, hidden_size = dh_sequence.shape
        if hidden_size != self.hidden_size or len(cache) != time_steps:
            raise ValueError("dh_sequence and cache must match the sequence dimensions")

        state_shape = (batch_size, hidden_size)
        dh = np.zeros(state_shape, dtype=self.cell.Wx.dtype) if dh_last is None else dh_last
        dc = np.zeros(state_shape, dtype=self.cell.Wx.dtype) if dc_last is None else dc_last
        dx = np.empty((batch_size, time_steps, self.cell.input_size), dtype=self.cell.Wx.dtype)
        grads = {
            "Wx": np.zeros_like(self.cell.Wx),
            "Wh": np.zeros_like(self.cell.Wh),
            "b": np.zeros_like(self.cell.b),
        }

        cell_backward = self.cell.backward
        for t in range(time_steps - 1, -1, -1):
            dx[:, t, :], dh, dc, step_grads = cell_backward(dh + dh_sequence[:, t, :], dc, cache[t])
            grads["Wx"] += step_grads["Wx"]
            grads["Wh"] += step_grads["Wh"]
            grads["b"] += step_grads["b"]

        return dx, dh, dc, grads
