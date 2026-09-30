import os
import numpy as np

from YourName.A1codes import preprocessCCS, runCCS


def main():
    # Find ccsData relative to this tester file.
    assignment_folder = os.path.dirname(os.path.abspath(__file__))
    dataset_folder = os.path.join(assignment_folder, "ccsData")

    # Check that the Excel file exists before loading it.
    excel_file = os.path.join(dataset_folder, "Concrete_Data.xls")

    if not os.path.isfile(excel_file):
        raise FileNotFoundError(
            f"Could not find the dataset file: {excel_file}"
        )

    # --------------------------------------------------
    # Test Q1(e.1): preprocessing
    # --------------------------------------------------
    X, y = preprocessCCS(dataset_folder)

    print("Q1(e.1): Preprocessing")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    assert X.ndim == 2, "X must be a 2-D array."
    assert X.shape[1] == 8, "X must contain 8 raw feature columns."
    assert y.shape == (X.shape[0], 1), "y must have shape (n, 1)."
    assert X.shape[0] > 0, "The dataset must not be empty."
    assert np.all(np.isfinite(X)), "X contains NaN or infinity."
    assert np.all(np.isfinite(y)), "y contains NaN or infinity."

    print("Preprocessing checks passed.")

    # --------------------------------------------------
    # Test Q1(e.2): regression experiments
    # --------------------------------------------------
    print("\nQ1(e.2): Running 50 experiments...")
    train_loss, test_loss = runCCS(dataset_folder)

    assert train_loss.shape == (3, 3), (
        "train_loss must have shape (3, 3)."
    )
    assert test_loss.shape == (3, 3), (
        "test_loss must have shape (3, 3)."
    )
    assert np.all(np.isfinite(train_loss)), (
        "Training losses contain NaN or infinity."
    )
    assert np.all(np.isfinite(test_loss)), (
        "Test losses contain NaN or infinity."
    )
    assert np.all(train_loss >= 0), (
        "Training losses must be nonnegative."
    )
    assert np.all(test_loss >= 0), (
        "Test losses must be nonnegative."
    )

    # Display tables in the same order as the report.
    model_names = ["L2 model", "L1 model", "Linf model"]

    for title, losses in [
        ("Average training losses", train_loss),
        ("Average test losses", test_loss),
    ]:
        print(f"\n{title}")
        print(
            f"{'Model':<12}"
            f"{'L2 loss':>14}"
            f"{'L1 loss':>14}"
            f"{'Linf loss':>14}"
        )

        for model_name, row in zip(model_names, losses):
            print(
                f"{model_name:<12}"
                f"{row[0]:>14.6f}"
                f"{row[1]:>14.6f}"
                f"{row[2]:>14.6f}"
            )

    print("\nAll basic checks passed.")


if __name__ == "__main__":
    main()