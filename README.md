# Build an LSTM from scratch

Implement a small, batch-first LSTM using only Python and NumPy. The starter code
is intentionally incomplete: `TODO` functions are your challenge, not a hint to
install a deep-learning framework.

## Setup

```bash
cd /Users/adam/Documents/project/lstm-implementation
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

Tests initially fail with `NotImplementedError`. Work through them in order:

1. `sigmoid` and `LSTMCell` parameter initialization.
2. One-step forward pass and its cache.
3. Sequence forward pass.
4. Backpropagation through time (BPTT).
5. Finite-difference gradient checks.
6. A tiny learning task.

To work specifically on the cell's forward pass, run:

```bash
python -m pytest tests/test_cell.py -q
```

To focus on the forward-pass test alone:

```bash
python -m pytest tests/test_cell.py::test_step_shapes_and_recurrence_equations -q
```

## Layout

```text
src/lstm/
  activations.py   Stable nonlinearities
  cell.py          One LSTM step and its backward pass
  model.py         Sequence unrolling and BPTT
tests/
  test_activations.py
  test_cell.py
  test_model.py
  test_gradients.py
  test_learning.py
```

## Conventions

Inputs are batch-first: `x` has shape `(batch, time, input_size)`.
Hidden and cell states have shape `(batch, hidden_size)`. Gate order is
**input, forget, candidate, output** (`i, f, g, o`), and the combined affine
transform is `x @ Wx + h_prev @ Wh + b`. The cell update is
`c = f * c_prev + i * tanh(g)` and `h = o * tanh(c)`.

Use `float64` while developing gradients. Do not use autodiff, a neural-network
library, or numerical gradients in the implementation. Numerical gradients
belong only in the verification tests.

## Challenge rules

- Implement every TODO without copying an LSTM implementation.
- Keep the public signatures and tensor conventions unchanged.
- Run the tests after each stage; diagnose failures rather than weakening tests.
- Add tests for any extra behavior you introduce.

The test suite checks shapes, recurrence identities, state propagation,
parameter-gradient finite differences, and learning on a tiny copy task. These
are strong executable checks, not a machine-checked proof of correctness.
