import numpy as np
import YourName.A1codes

testdata = np.loadtxt('toy_data/regression_train.csv', delimiter=',', skiprows=1)

l2 = YourName.A1codes.minimizeL2(testdata[:, 0:1],testdata[:, 1:2])
l1 = YourName.A1codes.minimizeL1(testdata[:, 0:1],testdata[:, 1:2])
linf = YourName.A1codes.minimizeLinf(testdata[:, 0:1],testdata[:, 1:2])

print(l2, l1, linf)