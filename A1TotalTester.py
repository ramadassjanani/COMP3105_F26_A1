"""
This script tests all functions from Question 1 and Question 2 with easy-to-read
diagnostics, side-by-side expected vs. actual comparisons, and clear pass/fail
verdicts.
"""

import os
import sys
import numpy as np

# Automatically find project root so imports and datasets work anywhere
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)
sys.path.append(os.path.join(CURRENT_DIR, "YourName"))

try:
  import YourName.A1codes as a1
except ImportError:
  try:
    import YourName.A1codes as a1
  except ImportError:
    print(
        "❌ [CRITICAL ERROR] Could not import A1codes.py! Make sure"
        " YourName/A1codes.py exists."
    )
    sys.exit(1)


def print_header(title):
  print("\n" + "=" * 70)
  print(f"  {title}")
  print("=" * 70)


def print_step(step_name, detail=""):
  print(f"\n▶ [{step_name}] {detail}")


# =====================================================================
# TEST 1: Question 1(a, b, c) - Toy Data Verification (Assignment Table 3)
# =====================================================================
def test_q1_toy_data():
  print_header("TEST 1: Q1(a, b, c) Regression Solvers on Toy Data")
  toy_train_path = os.path.join(CURRENT_DIR, "toy_data", "regression_train.csv")

  if not os.path.isfile(toy_train_path):
    print(
        f"⚠️  Skipping: Toy dataset not found at {toy_train_path}. Check folder"
        " name."
    )
    return

  # 1. Load and augment toy data
  data = np.loadtxt(toy_train_path, delimiter=",", skiprows=1)
  X_raw = data[:, 0:1]
  X = np.concatenate([np.ones_like(X_raw), X_raw], axis=1)  # Augment bias
  y = data[:, 1:2]

  print_step(
      "1. Optimizing Models", "Solving L2, L1, and Linf on regression_train.csv"
  )
  w_l2 = a1.minimizeL2(X, y)
  w_l1 = a1.minimizeL1(X, y)
  w_linf = a1.minimizeLinf(X, y)

  # Expected weights from Assignment Page 6
  targets = {
      "L2 Model": (w_l2, np.array([[-26.72481802], [-1.1663904]])),
      "L1 Model": (w_l1, np.array([[-26.88576639], [-1.16315391]])),
      "Linf Model": (w_linf, np.array([[-25.3365398], [-1.39556938]])),
  }

  print("\n--- Weight Comparison (Your Output vs Assignment Specification) ---")
  all_weights_ok = True
  for name, (actual, expected) in targets.items():
    diff = np.max(np.abs(actual.flatten() - expected.flatten()))
    status = "✅ PASS" if diff < 1e-4 else "❌ FAIL"
    if diff >= 1e-4:
      all_weights_ok = False
    print(f"{name:<12} | Status: {status} | Max Diff: {diff:.6e}")
    print(f"  Got:      {actual.flatten()}")
    print(f"  Expected: {expected.flatten()}")

  print_step("2. Verifying Training Losses against Assignment Table 3")
  # Compute actual losses
  computed_losses = []
  for w in [w_l2, w_l1, w_linf]:
    res = np.abs(X @ w - y)
    l2_loss = np.sum(res**2) / (2.0 * len(y))
    l1_loss = np.mean(res)
    linf_loss = np.max(res)
    computed_losses.append([l2_loss, l1_loss, linf_loss])
  computed_losses = np.array(computed_losses)

  # Assignment Table 3 expected losses
  expected_table3 = np.array([
      [2.00305568, 1.56314076, 7.31711154],
      [2.01278477, 1.55829245, 7.46827750],
      [2.36347873, 1.72061687, 6.62153570],
  ])

  row_labels = ["L2 Model", "L1 Model", "Linf Model"]
  print(
      f"{'Model':<12} | {'L2 Loss (Got/Exp)':<22} | {'L1 Loss (Got/Exp)':<22} |"
      " {'Linf Loss (Got/Exp)':<22}"
  )
  print("-" * 88)
  for idx, label in enumerate(row_labels):
    g = computed_losses[idx]
    e = expected_table3[idx]
    print(
        f"{label:<12} | {g[0]:.4f} / {e[0]:.4f}         |"
        f" {g[1]:.4f} / {e[1]:.4f}         | {g[2]:.4f} / {e[2]:.4f}"
    )

  if all_weights_ok:
    print(
        "\n✅ [RESULT] Q1 Solvers (minimizeL2, minimizeL1, minimizeLinf) are"
        " mathematically exact!"
    )
  else:
    print(
        "\n❌ [RESULT] Differences detected! Check your G/h constraints in"
        " minimizeL1/Linf."
    )


# =====================================================================
# TEST: Question 1(d) - Synthetic Regression (Tables 1 & 2)
# =====================================================================
def test_q1d_synthetic_regression():
  print_header("TEST: Q1(d) Synthetic Regression Experiments (Tables 1 & 2)")
  print_step(
      "Running 50 runs of synRegExperiments() (L2, L1, Linf models across 3"
      " loss metrics)..."
  )

  # Run the 50 repetitions
  train_loss, test_loss = a1.synRegExperiments()

  # Validate return shapes: both must be 3x3 matrices
  assert train_loss.shape == (3, 3), (
      f"train_loss must have shape (3, 3), got {train_loss.shape}"
  )
  assert test_loss.shape == (3, 3), (
      f"test_loss must have shape (3, 3), got {test_loss.shape}"
  )
  assert np.all(np.isfinite(train_loss)) and np.all(np.isfinite(test_loss)), (
      "Loss matrices contain NaN or Inf values!"
  )

  model_names = ["L2 model", "L1 model", "Linf model"]

  # Table 1: Training losses
  print("\n" + "=" * 65)
  print("Table 1: Different training losses for different models")
  print("=" * 65)
  print(
      f"{'Model':<14} | {'L2 loss':>12} | {'L1 loss':>12} | {'Linf loss':>12}"
  )
  print("-" * 65)
  for name, row in zip(model_names, train_loss):
    print(f"{name:<14} | {row[0]:>12.6f} | {row[1]:>12.6f} | {row[2]:>12.6f}")

  # Table 2: Test losses
  print("\n" + "=" * 65)
  print("Table 2: Different test losses for different models")
  print("=" * 65)
  print(
      f"{'Model':<14} | {'L2 loss':>12} | {'L1 loss':>12} | {'Linf loss':>12}"
  )
  print("-" * 65)
  for name, row in zip(model_names, test_loss):
    print(f"{name:<14} | {row[0]:>12.6f} | {row[1]:>12.6f} | {row[2]:>12.6f}")

  print("\n✅ [RESULT] Q1(d) Synthetic Regression Tables generated successfully!")


# =====================================================================
# TEST 2: Question 1(e) - Concrete Compressive Strength (CCS)
# =====================================================================
def test_q1e_ccs():
  print_header("TEST 2: Q1(e) Real-World Regression (CCS Dataset)")
  dataset_folder = os.path.join(CURRENT_DIR, "ccsData")

  print_step(
      "1. Testing preprocessCCS", f"Checking folder: {dataset_folder}"
  )
  if not os.path.exists(dataset_folder):
    print(f"❌ Folder '{dataset_folder}' does not exist.")
    return

  X, y = a1.preprocessCCS(dataset_folder)
  print(f"  • Feature Matrix (X) Shape: {X.shape} (Expected: (1030, 8))")
  print(f"  • Target Vector  (y) Shape: {y.shape} (Expected: (1030, 1))")

  assert X.shape == (1030, 8), "X shape is incorrect!"
  assert y.shape == (1030, 1), "y shape is incorrect!"
  assert np.all(np.isfinite(X)) and np.all(np.isfinite(y)), (
      "Data has NaNs or Infs!"
  )
  print("  ✅ Preprocessing checks passed cleanly.")

  print_step("2. Running 50 Train/Test Experiment Splits (runCCS)...")
  train_loss, test_loss = a1.runCCS(dataset_folder)

  model_names = ["L2 model", "L1 model", "Linf model"]
  for title, matrix in [
      ("Average Training Losses (50 runs)", train_loss),
      ("Average Test Losses (50 runs)", test_loss),
  ]:
    print(f"\n  {title}:")
    print(
        f"  {'Model':<12} | {'L2 loss':>12} | {'L1 loss':>12} |"
        f" {'Linf loss':>12}"
    )
    print("  " + "-" * 52)
    for name, row in zip(model_names, matrix):
      print(f"  {name:<12} | {row[0]:>12.4f} | {row[1]:>12.4f} | {row[2]:>12.4f}")

  print("\n✅ [RESULT] Q1(e) CCS experiment completed successfully!")


# =====================================================================
# TEST 3: Question 2(a) - Objective, Gradient, and find_opt
# =====================================================================
def test_q2a_optimizer():
  print_header("TEST 3: Q2(a) Gradient and Optimizer Checks")
  np.random.seed(42)

  n, d = 20, 3
  X = np.random.randn(n, d)
  y = np.random.randn(n, 1)
  w = np.random.randn(d, 1)

  print_step("1. Checking Output Shapes and Types")
  obj = a1.linearRegL2Obj(w, X, y)
  grad = a1.linearRegL2Grad(w, X, y)

  print(
      f"  • Objective is scalar float: {isinstance(obj, (float, np.floating))} (value={obj:.4f})"
  )
  print(f"  • Gradient has shape (d, 1): {grad.shape == (d, 1)} ({grad.shape})")

  print_step("2. Comparing find_opt vs. Analytic Solution (Debug Hint)")
  w_analytic = np.linalg.solve(X.T @ X, X.T @ y)
  w_numerical = a1.find_opt(a1.linearRegL2Obj, a1.linearRegL2Grad, X, y)

  error = np.max(np.abs(w_analytic - w_numerical))
  print(f"  • Analytic w:    {w_analytic.flatten()}")
  print(f"  • find_opt w:    {w_numerical.flatten()}")
  print(f"  • Max Absolute Difference: {error:.4e}")

  if error < 1e-4:
    print(
        "  ✅ find_opt converged to the analytic solution within numerical"
        " tolerance!"
    )
  else:
    print(
        "  ❌ find_opt diverged from analytic solution. Check find_opt wrappers."
    )


# =====================================================================
# TEST 4: Question 2(c) - Synthetic Binary Classification
# =====================================================================
def test_q2c_syn_cls():
  print_header(
      "TEST 4: Q2(c) Synthetic Classification Experiments (Tables 5 & 6)"
  )
  print_step(
      "Running 50 sweeps over m, dim1, and dim2 (this may take ~10-15"
      " seconds)..."
  )

  train_acc, test_acc = a1.synClsExperiments()

  print("\n--- Table 5: Training Accuracies ---")
  print("m    | Train Acc | dim1 | Train Acc | dim2 | Train Acc")
  print("-" * 55)
  m_vals = [10, 50, 100, 200]
  dims = [1, 2, 4, 8]
  for i in range(4):
    print(
        f"{m_vals[i]:<4} | {train_acc[i, 0]:.4f}    | {dims[i]:<4} |"
        f" {train_acc[i, 1]:.4f}    | {dims[i]:<4} | {train_acc[i, 2]:.4f}"
    )

  print("\n--- Table 6: Test Accuracies ---")
  print("m    | Test Acc  | dim1 | Test Acc  | dim2 | Test Acc")
  print("-" * 55)
  for i in range(4):
    print(
        f"{m_vals[i]:<4} | {test_acc[i, 0]:.4f}    | {dims[i]:<4} |"
        f" {test_acc[i, 1]:.4f}    | {dims[i]:<4} | {test_acc[i, 2]:.4f}"
    )

  print("\n✅ [RESULT] Q2(c) Tables generated successfully!")


# =====================================================================
# TEST 5: Question 2(d) - Breast Cancer Wisconsin (BCW)
# =====================================================================
def test_q2d_bcw():
  print_header("TEST 5: Q2(d) Real-World Binary Classification (BCW)")
  dataset_folder = os.path.join(CURRENT_DIR, "bcwData")

  print_step(
      "1. Testing preprocessBCW", f"Checking folder: {dataset_folder}"
  )
  if not os.path.exists(dataset_folder):
    print(f"❌ Folder '{dataset_folder}' does not exist.")
    return

  X, y = a1.preprocessBCW(dataset_folder)
  print(f"  • Feature Matrix (X) Shape: {X.shape} (Expected: (569, 30))")
  print(f"  • Target Vector  (y) Shape: {y.shape} (Expected: (569, 1))")
  print(
      f"  • Target values strictly {0, 1}:"
      f" {set(np.unique(y)).issubset({0.0, 1.0})}"
  )

  print_step("2. Running 50 Train/Test Experiment Splits (runBCW)...")
  train_acc, test_acc = a1.runBCW(dataset_folder)

  print(f"\n  Average Training Accuracy: {train_acc * 100:.2f}%")
  print(f"  Average Test Accuracy:     {test_acc * 100:.2f}%")

  assert 0.85 <= train_acc <= 1.0, (
      "Training accuracy unexpectedly low for BCW dataset!"
  )
  assert 0.85 <= test_acc <= 1.0, (
      "Test accuracy unexpectedly low for BCW dataset!"
  )

  print("\n✅ [RESULT] Q2(d) BCW experiment passed with expected accuracy!")


if __name__ == "__main__":
  test_q1_toy_data()
  test_q1d_synthetic_regression()  # <--- Generates Table 1 & Table 2
  test_q1e_ccs()
  test_q2a_optimizer()
  test_q2c_syn_cls()
  test_q2d_bcw()
  print("\n" + "=" * 70)
  print("  🎉 ALL TESTS FINISHED!")
  print("=" * 70)