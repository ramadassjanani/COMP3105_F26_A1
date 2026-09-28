import numpy as np
import YourName.A1codes

testdata = np.loadtxt('toy_data/regression_train.csv', delimiter=',', skiprows=1)
X = testdata[:, 0:1]
X = np.concatenate([np.ones_like(X), X], axis=1)
y = testdata[:, 1:2]

l2 = YourName.A1codes.minimizeL2(X, y)
l1 = YourName.A1codes.minimizeL1(X, y)
linf = YourName.A1codes.minimizeLinf(X, y)

weights = [l2,l1,linf]
lossFunc  = [YourName.A1codes.l2Loss, YourName.A1codes.l1Loss, YourName.A1codes.linfLoss]

print(l2)
print(l1)
print(linf)

for x in weights:
    for f in lossFunc:
        print(f(X, y, x))