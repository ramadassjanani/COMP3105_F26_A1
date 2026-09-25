import cvxopt
import numpy as np
#import YourName.l1 as l1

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

def minimizeLinf(X, y):
    # first d variables are w, second n variables are delta
        n, d = X.shape
        #print(n, " " , d)
        #print(y.shape)
    
    
        c = cvxopt.matrix(np.concatenate([np.zeros(d), np.ones(1)]))
        G = cvxopt.matrix(np.concatenate([np.concatenate([np.zeros_like(X), -np.ones((n,1))], axis=1),
                            np.concatenate([X, -np.ones((n,1))], axis=1),
                            np.concatenate([-X, -np.ones((n,1))], axis=1)
                            ]))
        
        h = cvxopt.matrix(np.concatenate([np.zeros_like(y), y, -y]))
        #print(c)
        #print('-----------')
        #print(G)
        #print('-----------')
        #print(h)
        #print('-----------')
    
        cvxopt.solvers.options["show_progress"] = False
        res = cvxopt.solvers.lp(c, G, h) #Wrong Input format
        #print(res)
        w = res['x'][:d]
        #print(w)
        return np.array(w)

def l1Loss(X, y, w):
    return np.sum(np.abs(X @ w - y))

def l2Loss(X, y, w):
    return np.sum((X @ w - y) ** 2)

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

    #DONE: Change the following random seed to one of your student IDs
    np.random.seed(101305992)

    for r in range(n_runs):
        w_true = np.random.randn(d + 1, 1)
        Xtrain, ytrain = genData(n_train, is_training=True)
        Xtest, ytest = genData(n_test, is_training=False)

        w_L2 = minimizeL2(Xtrain, ytrain)
        w_L1 = minimizeL1(Xtrain, ytrain)
        w_Linf = minimizeLinf(Xtrain, ytrain)

        print("SHAPES:")
        print(Xtrain.shape)
        print(ytrain.shape)
        print(w_L2.shape)
        print(w_L1.shape)
        print(w_Linf.shape)
        print(Xtest.shape)
        print(ytest.shape)

        # TODO: Evaluate the three models' performance (for each model,
        # calculate the L2, L1 and L infinity losses on the training
        # data). Save them to`train_loss`

        l1_train_loss = l1Loss(Xtrain, ytrain, w_L1)
        l2_train_loss = l2Loss(Xtrain, ytrain, w_L2)
        linf_train_loss = linfLoss(Xtrain, ytrain, w_Linf)

        l1_test_loss = l1Loss(Xtest, ytest, w_L1)
        l2_test_loss = l2Loss(Xtest, ytest, w_L2)
        linf_test_loss = linfLoss(Xtest, ytest, w_Linf)

        # TODO: Evaluate the three models' performance (for each model,
        # calculate the L2, L1 and L infinity losses on the test
        # data). Save them to`test_loss`

# TODO: compute the average losses over runs

# TODO: return a 3-by-3 training loss variable and a 3-by-3 test loss variable