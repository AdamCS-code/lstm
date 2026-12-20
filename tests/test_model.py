import numpy as np
import pytest

from lstm.model import LSTM


def test_sequence_shapes_and_zero_length_sequence():
    model = LSTM(2, 3, seed=3)
    x = np.ones((4, 5, 2))
    hs, (h_last, c_last), cache = model.forward(x)
    assert hs.shape == (4, 5, 3)
    np.testing.assert_allclose(hs[:, -1], h_last)
    assert c_last.shape == (4, 3)
    assert cache is not None
    empty, (h0, c0), _ = model.forward(np.zeros((4, 0, 2)))
    assert empty.shape == (4, 0, 3)
    np.testing.assert_array_equal(h0, 0)
    np.testing.assert_array_equal(c0, 0)


def test_bptt_shapes():
    model = LSTM(2, 3, seed=2)
    x = np.ones((2, 4, 2))
    hs, _, cache = model.forward(x)
    dx, dh0, dc0, grads = model.backward(np.ones_like(hs), cache)
    assert dx.shape == x.shape
    assert dh0.shape == dc0.shape == (2, 3)
    assert set(grads) == {"Wx", "Wh", "b"}


def test_rejects_wrong_rank():
    with pytest.raises(ValueError):
        LSTM(2, 3).forward(np.zeros((2, 2)))
