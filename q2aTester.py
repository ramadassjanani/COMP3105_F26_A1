import numpy as np
import autograd as ag
#import autograd.numpy as np
import YourName.A1codes as A1codes

testdata = np.loadtxt('toy_data/classification_train.csv', delimiter=',', skiprows=1)
X = testdata[:, 0:2]
X = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
y = testdata[:, 2:3]

l2 = A1codes.minimizeL2(X, y)
l1 = A1codes.minimizeL1(X, y)
linf = A1codes.minimizeLinf(X, y)

#weights = [l2,l1,linf]
lossFunc  = [ A1codes.l2Loss, A1codes.l1Loss, A1codes.linfLoss]

#print(A1codes.linearRegL2Grad(l2, X, y))
gradient = ag.grad(A1codes.linearRegL2Obj)
w = np.array(np.zeros((X.shape[1], 1), dtype=float))

logGradient = ag.grad(A1codes.logisticRegObj)
logW = np.array(np.zeros((X.shape[1], 1), dtype=float))
logWMine = np.array(np.zeros((X.shape[1], 1), dtype=float))
#print(w)
#print(w.shape, X.shape, y.shape)
#print(A1codes.linearRegL2Obj(w, X, y))

print(X.shape, y.shape, w.shape)

for i in range(10000):
 #w -= 0.01 * gradient(w, X, y)
 #print(np.sum(gradient(w, X, y) - A1codes.linearRegL2Grad(w, X, y)))
 logW -= 0.01 * logGradient(logW, X, y)
 logWMine -= 0.01 * A1codes.logisticRegGrad(logWMine, X, y)
 diff = np.sum(logGradient(logW, X, y) - A1codes.logisticRegGrad(logWMine, X, y))
 if diff > 0.01:
    print(diff)

#print(A1codes.linearRegL2Obj(w, X, y), A1codes.l2Loss(X, y, l2))
#print(w, l2)

print("Running scipy optimization...")

print(A1codes.find_opt(A1codes.logisticRegObj, A1codes.logisticRegGrad, X, y))
print(logW)
 

'''
train_losses, test_losses = A1codes.synRegExperiments()

print(train_losses)
print(test_losses)

print("Running CCS data preprocessing...")
X ,y = A1codes.preprocessCCS('/Users/owner/Documents/GitHub/COMP3105_F26_A1/ccsData')
print(X.shape, y.shape)
'''