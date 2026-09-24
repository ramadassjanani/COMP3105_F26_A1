import cvxopt
import numpy as np

def minimizeL2(X,y):
    fst = np.linalg.inv(X.T @ X)
    snd = X.T @ y
    return fst @ snd

def minimizeL1(X, y):
    # first d variables are w, second n variables are delta
    n, d = X.shape
    print(n, " " , d)


    c = cvxopt.matrix(np.concatenate([np.zeros(n), np.ones(d)]))
    G = cvxopt.matrix(np.concatenate([np.concatenate([np.zeros_like(X), -np.eye(n)], axis=1),
                        np.concatenate([X, -np.eye(n)], axis=1),
                        np.concatenate([X, -np.eye(n)], axis=1)
                        ]))
    
    h = cvxopt.matrix(np.concatenate([np.zeros_like(y), y, -y]))
    print(c)
    print(G)
    print(h)

    cvxopt.solvers.options["show_progress"] = False
    res = cvxopt.solvers.lp(c, G, h)
    print(res)
    w = res['x'][-d:]
    print(w)
    return np.array(w)