"""q2cTester.py

Test runner and table formatter for Question 2 (c.1) synthetic binary
classification experiments.
"""

import os
import sys
import numpy as np
import pandas as pd

# Ensure imports work whether run from the project root or YourName/
sys.path.append(os.path.abspath("."))
sys.path.append(os.path.abspath("YourName"))

try:
    from YourName.A1codes import synClsExperiments
except ImportError:
    try:
        from YourName.A1codes import synClsExperiments
    except ImportError:
        raise ImportError(
            "Could not find A1codes.py. Ensure this script is placed in your"
            " COMP3105_A1/ directory."
        )


def main():
    print("=" * 65)
    print("Running Question 2 (c.1): Synthetic Binary Classification...")
    print("=" * 65)

    # Runs 50 iterations over the three hyperparameter sweeps
    train_acc, test_acc = synClsExperiments()

    m_vals = [10, 50, 100, 200]
    dim1_vals = [1, 2, 4, 8]
    dim2_vals = [1, 2, 4, 8]

    # Format Table 5: Training accuracies matching assignment layout
    df_train = pd.DataFrame({
        "m": m_vals,
        "Train Accuracy": train_acc[:, 0],
        "dim1": dim1_vals,
        "Train Accuracy ": train_acc[:, 1],
        "dim2": dim2_vals,
        "Train Accuracy  ": train_acc[:, 2],
    })

    # Format Table 6: Test accuracies matching assignment layout
    df_test = pd.DataFrame({
        "m": m_vals,
        "Test Accuracy": test_acc[:, 0],
        "dim1": dim1_vals,
        "Test Accuracy ": test_acc[:, 1],
        "dim2": dim2_vals,
        "Test Accuracy  ": test_acc[:, 2],
    })

    print("\n" + "=" * 65)
    print("Table 5: Training accuracies with different hyper-parameters")
    print("=" * 65)
    print(df_train.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 65)
    print("Table 6: Test accuracies with different hyper-parameters")
    print("=" * 65)
    print(df_test.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Export CSVs for easy copy-pasting into your LaTeX / Word report
    df_train.to_csv("Table5_Train_Acc.csv", index=False)
    df_test.to_csv("Table6_Test_Acc.csv", index=False)
    print(
        "\n[✓] Results exported to Table5_Train_Acc.csv and Table6_Test_Acc.csv"
    )


if __name__ == "__main__":
    main()