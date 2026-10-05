import cvxopt
import os
import numpy as np
import pandas as pd
import autograd as ag
import scipy as sp

# QUESTION 1: Linear Regression

# a. L2 Regression
def minimizeL2(X,y):
    """
    X : np.ndarray, shape (n, d), Feature/design matrix.
    y : np.ndarray, shape (n, 1), Target column vector.
    w : np.ndarray, shape (d, 1), Optimal L2 regression weights.
    """
    fst = np.linalg.inv(X.T @ X)
    snd = X.T @ y
    return fst @ snd

# b.   L1 Regression
# b.1. Completed in A1Report.pdf
# b.2. Corrected Implementation
def minimizeL1(X, y):
    """
        X : np.ndarray, shape (n, d), Feature/design matrix.
        y : np.ndarray, shape (n, 1), Target column vector.
        w : np.ndarray, shape (d, 1), Optimal L1 regression weights.
        
        Since X has shape (n, d), w must have d-entries so that Xw is valid.
        Since δ bounds the n residuals in Xw-y, it must have n entries.
        """
    # first d variables are w, second n variables are delta
    n, d = X.shape

    #  Tells the solver what to minimize
    c = np.concatenate([np.zeros(d), np.ones(n)])
    # c = np.concatenate([np.zeros(n), np.ones(d)])

    # Tells the solver how the constraints work
    G = np.concatenate([
        # {δ ⪰ 0} turns to {-δ ⪯ 0} since CVXOPT  requires “less-than-or-equal-to” form
        np.concatenate([np.zeros_like(X), -np.eye(n)], axis=1),
        
        # {Xw−y ⪯ δ} rearranges to {Xw-δ ⪯ y}
        np.concatenate([X, -np.eye(n)], axis=1),
        
        # {y−Xw ⪯ δ} rearranges to {-Xw-δ ⪯ -y}
        np.concatenate([-X, -np.eye(n)], axis=1),
        # np.concatenate([X, -np.eye(n)], axis=1),
    ])

    # Provides the matching bounds
    # Contains the right-hand side of every inequality in Gz <= h, h=[0n; y; -y]
    h = np.concatenate([np.zeros_like(y), y, -y])

    # Tells CVXOPT not to print its iterative progress messages to the terminal.
    cvxopt.solvers.options["show_progress"] = False
    
    # Find the vector z that minimizes c.T @ z, while satisfying every inequality in G @ z <= h.
    res = cvxopt.solvers.lp(
        cvxopt.matrix(c, tc='d'),
        cvxopt.matrix(G, tc='d'),
        cvxopt.matrix(h, tc='d')
    )
    # res = cvxopt.solvers.lp(c, G, h)
    
    w = res['x'][:d]
    # w = res['x'][-d:]
    
    return np.array(w)

# c.    L∞ Regression
# c.1.  Completed in A1Report.pdf
# c.2.  Completed in A1Report.pdf
# c.3.  Completed in A1Report.pdf
# c.4.  Completed in A1Report.pdf
# c.5.  Implementation
def minimizeLinf(X, y):
        #Get data shape
        n, d = X.shape

        # Define the C.T
        # c is (d + 1) x 1
        c = cvxopt.matrix(np.concatenate([np.zeros(d), np.ones(1)]), tc='d')
        # Force CVXOPT to make a double matrix ('d'), regardless of NumPy's dtype

        # Create constraint left side
        G = np.concatenate([
            # -δ <= 0  --> shape (1, d + 1)
            np.concatenate([np.zeros((1, d)), -np.ones((1, 1))], axis=1),
            # Xw - δ * 1_n <= y  --> shape (n, d + 1)
            np.concatenate([X, -np.ones((n, 1))], axis=1),
            # -Xw - δ * 1_n <= -y  --> shape (n, d + 1)
            np.concatenate([-X, -np.ones((n, 1))], axis=1),
        ])

        #Create constraint right side
        h = cvxopt.matrix(np.concatenate([np.zeros((1, 1)), y, -y]))

        #Solve
        cvxopt.solvers.options["show_progress"] = False
        
        res = cvxopt.solvers.lp(
            cvxopt.matrix(c, tc='d'),
            cvxopt.matrix(G, tc='d'),
            cvxopt.matrix(h, tc='d'),
        )

        #Extract weights
        w = res['x'][:d]

        return np.array(w)
     
# d.    Synthetic Regression Problem
# d.1.  Implementation
#Loss Calculators
def l1Loss(X, y, w):
    return np.sum(np.abs(X @ w - y)) * (1/X.shape[0])

def l2Loss(X, y, w):
    return np.sum((X @ w - y) ** 2) * (1/(2*X.shape[0]))

def linfLoss(X, y, w):
    return np.max(np.abs(X @ w - y))

def synRegExperiments():
     
    def genData(n_points, is_training=False):
        '''
        This function generates synthetic data
        '''
        X = np.random.randn(n_points, d) # input matrix
        X = np.concatenate((np.ones((n_points, 1)), X), axis=1) # augment input
        y = X @ w_true + np.random.randn(n_points, 1) * noise # ground truth label
        if is_training:
            y[0] *= -0.1
        return X, y

    n_runs = 50
    n_train = 30
    n_test = 1000
    d = 5
    noise = 0.2
    train_loss = np.zeros([n_runs, 3, 3]) # n_runs * n_models * n_metrics
    test_loss = np.zeros([n_runs, 3, 3]) # n_runs * n_models * n_metrics

    np.random.seed(101305992)

    lossFuncs = [l2Loss, l1Loss, linfLoss]

    for r in range(n_runs):
        w_true = np.random.randn(d + 1, 1)
        Xtrain, ytrain = genData(n_train, is_training=True)
        Xtest, ytest = genData(n_test, is_training=False)


        weights = [minimizeL2(Xtrain, ytrain),
                    minimizeL1(Xtrain, ytrain),
                    minimizeLinf(Xtrain, ytrain)]

        for x in range(len(weights)):
            for f in range(len(lossFuncs)):
                train_loss[r, x, f] = lossFuncs[f](Xtrain, ytrain, weights[x])
                test_loss[r, x, f] = lossFuncs[f](Xtest, ytest, weights[x])

    avg_train_loss = np.mean(train_loss, axis=0)
    avg_test_loss = np.mean(test_loss, axis=0)

    return avg_train_loss, avg_test_loss


# e.    Real-World Regression Problem
# e.1.  Implement function  {X, y = preprocessCCS(dataset folder)}
# e.2.  Implement function  {train loss, test loss = runCCS(dataset folder)}
def preprocessCCS(dataset_folder):
    file_path = os.path.join(dataset_folder, "Concrete_Data.xls")
    data = pd.read_excel(file_path)

    X = data.iloc[:, :-1].to_numpy()
    y = data.iloc[:, -1].to_numpy()[:, None]

    return X, y

def runCCS(dataset_folder):
    # Load raw features and target column.
    X, y = preprocessCCS(dataset_folder)
    n, d = X.shape

    # Add the intercept feature.
    X = np.concatenate((np.ones((n, 1)), X), axis=1)

    n_runs = 50

    # Dimensions: n_runs x n_models x n_metrics.
    train_loss = np.zeros((n_runs, 3, 3))
    test_loss = np.zeros((n_runs, 3, 3))

    # Replace 42 with your student ID.
    np.random.seed(101295791)

    for r in range(n_runs):
        # Random 50/50 train/test split.
        indices = np.random.permutation(n)
        split = n // 2

        train_indices = indices[:split]
        test_indices = indices[split:]

        Xtrain = X[train_indices]
        ytrain = y[train_indices]

        Xtest = X[test_indices]
        ytest = y[test_indices]

        # Model order: L2, L1, Linf.
        models = [
            minimizeL2(Xtrain, ytrain),
            minimizeL1(Xtrain, ytrain),
            minimizeLinf(Xtrain, ytrain),
        ]

        # Evaluate the three models' performance
        for model_index, w in enumerate(models):
            train_residual = Xtrain @ w - ytrain
            test_residual = Xtest @ w - ytest

            # Metric order: L2, L1, Linf.
            # Losses on the training data
            train_loss[r, model_index, :] = [
                0.5 * np.mean(train_residual ** 2),
                np.mean(np.abs(train_residual)),
                np.max(np.abs(train_residual)),
            ]

            # Losses on the test data
            test_loss[r, model_index, :] = [
                0.5 * np.mean(test_residual ** 2),
                np.mean(np.abs(test_residual)),
                np.max(np.abs(test_residual)),
            ]

    # Average over the run dimension.
    train_loss = np.mean(train_loss, axis=0)
    test_loss = np.mean(test_loss, axis=0)

    # Return a [3x3]-training loss variable and a [3x3]-test loss variable
    return train_loss, test_loss


# QUESTION 2: Logistic Regression

# a: Solving Linear Regression (Again)
# a.1: Implementation
def linearRegL2Obj(w, X, y):
    """Computes the L2 loss objective value (1 / (2n)) * ||Xw - y||_2^2.

    Inputs:
        w: d x 1 parameter vector (NumPy array)
        X: n x d feature matrix (NumPy array)
        y: n x 1 label vector (NumPy array)

    Returns:
        obj_val: scalar float
    """
    n = X.shape[0]
    # Prediction error: (Xw - y) has shape (n, 1)
    error = X @ w - y

    # Average squared error divided by 2
    obj_val = np.sum(error**2) / (2.0 * n)
    return float(obj_val)

def linearRegL2Grad(w, X, y):
    """Computes the analytic gradient of L2 loss: (1 / n) * X^T (Xw - y).

    Inputs:
        w: d x 1 parameter vector (NumPy array)
        X: n x d feature matrix (NumPy array)
        y: n x 1 label vector (NumPy array)

    Returns:
        gradient: d x 1 column vector
    """
    n = X.shape[0]
    # Analytic gradient for linear regression (no sigmoid!)
    gradient = (X.T @ (X @ w - y)) / n
    return gradient

# a.2: Implementation
def find_opt(obj_func, grad_func, X, y):
    """Finds the optimal parameter vector w using scipy.optimize.minimize.

    Inputs:
        obj_func: objective function taking (w, X, y) and returning a scalar
        grad_func: gradient function taking (w, X, y) and returning a (d x 1) vector
        X: n x d feature matrix
        y: n x 1 label vector

    Returns:
        w: d x 1 optimal parameter vector
    """
    d = X.shape[1]

    # Initialize a random 1-D array of parameters of size d
    w_0 = np.random.randn(d)

    # Define an objective function func that takes a single argument (w)
    def func(w):
        return obj_func(w.reshape(-1, 1), X, y)

    # Define a gradient function gd that takes a single argument (w)
    def gd(w):
        return grad_func(w.reshape(-1, 1), X, y).flatten()

    # print(w_0.shape, gd(w_0).shape, func(w_0))
    
    return sp.optimize.minimize(func, w_0, jac=gd)['x'][:, None]

# b: Solving Logistic Regression
# b.1: Completed in A1Report.pdf
# b.2: Completed in A1Report.pdf
# b.3: Implementation
def logisticRegObj(w, X, y):
    """
    Computes cross-entropy loss J(w) using stable logaddexp.
    
    Inputs:
        w: d x 1 parameter vector
        X: n x d feature matrix
        y: n x 1 label vector (0 or 1)
    
    Returns:
        obj_val: scalar float
    """
    # Score vector z = Xw
    z = X @ w

    # Using stable logaddexp identities derived in Q2(b.1) and Q2(b.2)
    # Term 1: y * logaddexp(0, -z)
    # Term 2: (1 - y) * logaddexp(z, 0)
    loss_elements = y * np.logaddexp(0.0, -z) + (1.0 - y) * np.logaddexp(z, 0.0)

    return float(np.mean(loss_elements))


def logisticRegGrad(w, X, y):

    """
    Computes analytic gradient (1/n) * X^T (sigma(Xw) - y).

    Inputs:
        w: d x 1 parameter vector
        X: n x d feature matrix
        y: n x 1 label vector (0 or 1)

    Returns:
        grad: d x 1 vector
    """

    n = X.shape[0]
    z = X @ w

    # expit() is the sigmoid function found in scipy.special.
    # Sigmoid function: σ(x) = 1 / (1 + e^(-x))
    sigmoid = sp.special.expit(z)

    # Gradient: (1/n) * X^T (sigma - y)
    return (X.T @ (sigmoid - y)) / n

# c: Synthetic Binary Classification Problem
# c1: Implementation
def synClsExperiments():
    def genData(n_points, dim1, dim2):
        # This function generates a two-class synthetic dataset.
        c0 = np.ones([1, dim1])    # class 0 center
        c1 = -np.ones([1, dim1])   # class 1 center

        # Class 0 input
        # Class 0: N(c0, I), Each class has n_points points.
        X0 = np.random.randn(n_points, dim1 + dim2)
        X0[:, :dim1] += c0

        # Class 1 input
        # Class 1: N(c1, I). Each class has n_points points.
        X1 = np.random.randn(n_points, dim1 + dim2)
        X1[:, :dim1] += c1
        
        X = np.concatenate((X0, X1), axis=0)

        # Augments the input matrix with a column of ones for the intercept term.
        X = np.concatenate((np.ones((2 * n_points, 1)), X), axis=1)
        y = np.concatenate([np.zeros([n_points, 1]), np.ones([n_points, 1])], axis=0)
        
        return X, y

    def runClsExp(m=100, dim1=2, dim2=2):
        # Train logistic regression and return train/test accuracies.
        n_test = 1000
        Xtrain, ytrain = genData(m, dim1, dim2)
        Xtest, ytest = genData(n_test, dim1, dim2)

        w_logit = find_opt(logisticRegObj, logisticRegGrad, Xtrain, ytrain)

        # Predict: class 1 iff sigma(Xw) >= 0.5, i.e. Xw >= 0.
        # Compute predicted labels of the training points
        ytrain_hat = (Xtrain @ w_logit >= 0).astype(float)
        
        # Compute the training set accuracy
        train_acc = np.mean(ytrain_hat == ytrain)

        # Compute predicted labels of the test points
        ytest_hat = (Xtest @ w_logit >= 0).astype(float)
        
        # Compute the test set accuracy
        test_acc = np.mean(ytest_hat == ytest)

        return train_acc, test_acc

    n_runs = 50
    train_acc = np.zeros([n_runs, 4, 3])  # runs x values x sweeps
    test_acc = np.zeros([n_runs, 4, 3])

    np.random.seed(101295791)

    for r in range(n_runs):
        # Sweep 1: training-set size.
        for i, m in enumerate((10, 50, 100, 200)):
            train_acc[r, i, 0], test_acc[r, i, 0] = runClsExp(m=m)
        # Sweep 2: number of informative features.
        for i, dim1 in enumerate((1, 2, 4, 8)):
            train_acc[r, i, 1], test_acc[r, i, 1] = runClsExp(dim1=dim1)
        # Sweep 3: number of noise features.
        for i, dim2 in enumerate((1, 2, 4, 8)):
            train_acc[r, i, 2], test_acc[r, i, 2] = runClsExp(dim2=dim2)

    # Average over the 50 runs.
    train_acc = np.mean(train_acc, axis=0)
    test_acc = np.mean(test_acc, axis=0)

    return train_acc, test_acc

# d: Real-World Binary Classification Problem
# d.1: Implementation _ X, y = preprocessBCW(dataset folder)
def preprocessBCW(dataset_folder):
    """
    Preprocess the Breast Cancer Wisconsin (BCW) dataset.
    Removes the ID column and maps target variable 'B' -> 0 and 'M' -> 1.

    Parameters:
        dataset_folder: str, absolute path to folder containing wdbc.data

    Returns:
        X: np.ndarray of shape (n, d), continuous feature matrix
        y: np.ndarray of shape (n, 1), binary target column vector
    """
    file_path = os.path.join(dataset_folder, "wdbc.data")
    
    # wdbc.data has no header: Line 1 is raw data.
    # column 0 is ID, column 1 is diagnosis ('M'/'B')
    # There are 30 continuous features in columns 2-31.
    df = pd.read_csv(file_path, header=None)

    # iloc = integer-location based indexing for selection by position
    # df.iloc[row_selection, column_selection]
    # .astype(float): Converts the boolean values to numbers: True becomes 1.0, and False becomes 0.0.
    # .to_numpy(): Converts the Pandas Series into a standard 1D NumPy array: array([1.0, 1.0, 0.0, ...])
    # [:, None]: Reshapes the 1D array into a 2D column vector with shape (n, 1).

    # Map diagnosis to binary: 'M' -> 1.0, 'B' -> 0.0
    y = (df.iloc[:, 1] == 'M').astype(float).to_numpy()[:, None]
    
    # Slices columns 2 to 31 (drops column 0 ID and column 1 label)
    X = df.iloc[:, 2:].to_numpy(dtype=np.float64)
    
    return X, y

# d.2: Implementation _ train_acc, test_acc = runBCW(dataset folder)
def runBCW(dataset_folder):
    """
    Runs 50 randomized 50/50 train-test splits on the BCW dataset using
    logistic regression, and returns average training and test accuracies.

    Parameters:
        dataset_folder: str, absolute path to folder containing wdbc.data

    Returns:
        avg_train_acc: float, average training accuracy over 50 runs
        avg_test_acc: float, average test accuracy over 50 runs
    """
    # 1. Load preprocessed features and labels
    X, y = preprocessBCW(dataset_folder)
    n, d = X.shape
    
    # 2. Augment X with an initial column of ones for the intercept term
    X = np.concatenate((np.ones((n, 1)), X), axis=1)
    
    n_runs = 50
    train_acc = np.zeros([n_runs])
    test_acc = np.zeros([n_runs])
    
    # Change seed to your student ID if required by the rubric
    np.random.seed(101295791)
    split = n // 2
    
    for r in range(n_runs):
        # Randomly shuffle row indices and split 50% train / 50% test
        indices = np.random.permutation(n)
        train_idx = indices[:split]
        test_idx = indices[split:]
        
        Xtrain, ytrain = X[train_idx], y[train_idx]
        Xtest, ytest = X[test_idx], y[test_idx]
        
        # Train logistic regression model using find_opt
        w = find_opt(logisticRegObj, logisticRegGrad, Xtrain, ytrain)
        
        # Predict: class 1 if Xw >= 0, else class 0
        ytrain_hat = (Xtrain @ w >= 0.0).astype(float)
        ytest_hat = (Xtest @ w >= 0.0).astype(float)
        
        # Calculate accuracy for this run
        train_acc[r] = np.mean(ytrain_hat == ytrain)
        test_acc[r] = np.mean(ytest_hat == ytest)
        
    # Return average training and test accuracy
    return float(np.mean(train_acc)), float(np.mean(test_acc))