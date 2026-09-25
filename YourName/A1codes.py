import cvxopt
import numpy as np
import cvxopt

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