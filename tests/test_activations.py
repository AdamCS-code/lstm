import numpy as np

from lstm.activations import sigmoid, sigmoid_derivative_from_output


def test_sigmoid_known_values_and_extremes():
    actual = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, [0.0, 0.5, 1.0], atol=1e-12)


def test_sigmoid_derivative():
    y = sigmoid(np.array([-2.0, 0.0, 2.0]))
    np.testing.assert_allclose(
        sigmoid_derivative_from_output(y), y * (1 - y), atol=1e-14
    )
