import numpy as np

def minimizeL2(X,y):
    fst = np.linalg.inv(X.T @ X)
    snd = X.T @ y
    return fst @ snd