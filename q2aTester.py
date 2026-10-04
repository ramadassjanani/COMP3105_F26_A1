"""Unit test suite for Assignment 1 - Question 2(a):

- linearRegL2Obj
- linearRegL2Grad
- find_opt
"""

import numpy as np
from scipy.optimize import check_grad

# Try importing from your submission file A1codes.py
# If run standalone, it will fall back to local reference definitions
try:
  from YourName.A1codes import find_opt, linearRegL2Grad, linearRegL2Obj

  print(
      "Found A1codes.py! Successfully imported linearRegL2Obj, linearRegL2Grad,"
      " find_opt.\n"
  )
except ImportError:
  print("Note: A1codes.py not found in directory. Using local reference code.\n")
  from scipy.optimize import minimize

  def linearRegL2Obj(w, X, y):
    n = X.shape[0]
    error = X @ w - y
    return float(np.sum(error**2) / (2.0 * n))

  def linearRegL2Grad(w, X, y):
    n = X.shape[0]
    return (X.T @ (X @ w - y)) / n

  def find_opt(obj_func, grad_func, X, y):
    d = X.shape[1]
    w_0 = np.random.randn(d)

    def func(w):
      return obj_func(w[:, None], X, y)

    def gd(w):
      return grad_func(w[:, None], X, y).ravel()

    return minimize(func, w_0, jac=gd)["x"][:, None]


def test_q2a():
  np.random.seed(42)
  print("=" * 65)
  print("Running Test Suite for Question 2(a)")
  print("=" * 65)

  # -------------------------------------------------------------
  # Test 1: Shape and Type Compliance
  # -------------------------------------------------------------
  print("[Test 1: Output types and shapes]")
  n, d = 30, 4
  X = np.random.randn(n, d)
  w = np.random.randn(d, 1)
  y = np.random.randn(n, 1)

  obj_val = linearRegL2Obj(w, X, y)
  grad = linearRegL2Grad(w, X, y)

  assert isinstance(
      obj_val, (float, np.floating)
  ), f"linearRegL2Obj must return a float scalar, got {type(obj_val)}"
  assert (
      np.ndim(obj_val) == 0
  ), f"linearRegL2Obj must return a 0-D scalar, got ndim={np.ndim(obj_val)}"
  print("  ✓ linearRegL2Obj returns a valid scalar float.")

  assert isinstance(
      grad, np.ndarray
  ), f"linearRegL2Grad must return a numpy array, got {type(grad)}"
  assert grad.shape == (
      d,
      1,
  ), f"linearRegL2Grad shape mismatch: expected ({d}, 1), got {grad.shape}"
  print(f"  ✓ linearRegL2Grad returns a column vector of shape ({d}, 1).\n")

  # -------------------------------------------------------------
  # Test 2: Hand-Calculated Ground Truth on Minimal Matrix
  # -------------------------------------------------------------
  print("[Test 2: Known values on simple dataset]")
  # X = [[1, 2], [3, 4]], w = [[1], [1]], y = [[5], [11]]
  # Xw = [[3], [7]] -> error = [[-2], [-4]]
  # sum of squared errors = (-2)^2 + (-4)^2 = 20
  # J(w) = 20 / (2 * 2) = 5.0
  # grad = (1/2) * [[1, 3], [2, 4]] @ [[-2], [-4]] = 0.5 * [[-14], [-20]] = [[-7], [-10]]
  X_toy = np.array([[1.0, 2.0], [3.0, 4.0]])
  y_toy = np.array([[5.0], [11.0]])
  w_toy = np.array([[1.0], [1.0]])

  expected_obj = 5.0
  expected_grad = np.array([[-7.0], [-10.0]])

  actual_obj = linearRegL2Obj(w_toy, X_toy, y_toy)
  actual_grad = linearRegL2Grad(w_toy, X_toy, y_toy)

  assert np.isclose(
      actual_obj, expected_obj
  ), f"Obj expected {expected_obj}, got {actual_obj}"
  assert np.allclose(
      actual_grad, expected_grad
  ), f"Grad expected {expected_grad.ravel()}, got {actual_grad.ravel()}"
  print(f"  ✓ Objective matched hand calculation: {actual_obj} == {expected_obj}")
  print(
      "  ✓ Gradient matched hand calculation:"
      f" {actual_grad.ravel().tolist()} == {expected_grad.ravel().tolist()}\n"
  )

  # -------------------------------------------------------------
  # Test 3: Numerical Finite-Difference Gradient Check
  # -------------------------------------------------------------
  print("[Test 3: Finite-difference gradient verification]")
  # SciPy's check_grad compares analytic gradient against numerical approximation
  func_1d = lambda w_flat: linearRegL2Obj(w_flat[:, None], X, y)
  grad_1d = lambda w_flat: linearRegL2Grad(w_flat[:, None], X, y).ravel()

  diff = check_grad(func_1d, grad_1d, w.ravel())
  print(f"  Analytic vs Finite-Difference Euclidean Norm Diff: {diff:.3e}")
  assert diff < 1e-5, f"Gradient difference too large: {diff}"
  print("  ✓ Analytic gradient matches numerical derivative perfectly!\n")

  # -------------------------------------------------------------
  # Test 4: find_opt Convergence to Analytic Solution
  # -------------------------------------------------------------
  print(
      "[Test 4: Debug Hint - find_opt vs Analytic Solution ((X^T X)^-1 X^T y)]"
  )
  w_ground_truth = np.array([[2.5], [-1.2], [0.8], [3.0]])
  y_data = X @ w_ground_truth + 0.05 * np.random.randn(n, 1)

  # Analytic closed-form solution from Q1(a)
  w_analytic = np.linalg.solve(X.T @ X, X.T @ y_data)

  # Numerical solution via find_opt from Q2(a.2)
  w_opt = find_opt(linearRegL2Obj, linearRegL2Grad, X, y_data)

  max_error = np.max(np.abs(w_analytic - w_opt))
  print(f"  Analytic solution w*:\n    {w_analytic.ravel()}")
  print(f"  find_opt solution w:\n    {w_opt.ravel()}")
  print(f"  Maximum absolute parameter difference: {max_error:.3e}")

  assert w_opt.shape == (
      d,
      1,
  ), f"find_opt must return shape ({d}, 1), got {w_opt.shape}"
  assert (
      max_error < 1e-4
  ), f"find_opt did not converge close to analytic solution. Max diff: {max_error}"
  print("  ✓ find_opt converged to the analytic solution within tolerance!\n")

  print("=" * 65)
  print("All Question 2(a) tests passed successfully!")
  print("=" * 65)


if __name__ == "__main__":
  test_q2a()