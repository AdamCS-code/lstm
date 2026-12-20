import numpy as np
import pytest

from lstm.cell import LSTMCell


def test_forget_bias_and_parameter_shapes():
    cell = LSTMCell(3, 2)
    assert cell.Wx.shape == (3, 8)
    assert cell.Wh.shape == (2, 8)
    assert cell.b.shape == (8,)
    np.testing.assert_array_equal(cell.b[2:4], 1.0)


def test_step_shapes_and_recurrence_equations():
    cell = LSTMCell(2, 3, seed=4)
    x = np.ones((4, 2))
    h0 = np.zeros((4, 3))
    c0 = np.zeros((4, 3))
    h, c, cache = cell.forward(x, h0, c0)
    assert h.shape == c.shape == (4, 3)
    assert cache is not None
    assert np.all(np.isfinite(h)) and np.all(np.isfinite(c))


def test_rejects_incompatible_input_shape():
    cell = LSTMCell(2, 3)
    with pytest.raises(ValueError):
        cell.forward(np.zeros((2, 4)), np.zeros((2, 3)), np.zeros((2, 3)))
