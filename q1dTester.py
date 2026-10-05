import numpy as np
import YourName.A1codes as A1codes
import os

testdata = np.loadtxt('toy_data/regression_train.csv', delimiter=',', skiprows=1)
X = testdata[:, 0:1]
X = np.concatenate([np.ones_like(X), X], axis=1)
y = testdata[:, 1:2]

l2 = A1codes.minimizeL2(X, y)
l1 = A1codes.minimizeL1(X, y)
linf = A1codes.minimizeLinf(X, y)

weights = [l2,l1,linf]
lossFunc  = [ A1codes.l2Loss, A1codes.l1Loss, A1codes.linfLoss]

print("-" * 65)

print("\nCalculated Weights: \n")
print("L2: \n", l2)
print("L1: \n", l1)
print("Linf: \n", linf)

print("\n", "-" * 65)

#Calc Losses
print("\nCalculated Losses in order of L2, L1, Linf weights: \n")
for x in weights:
    print("\nCalculated Loss of Type: L2 | L1 | Linf ")
    print(lossFunc[0](X, y, x)," | ", lossFunc[1](X, y, x), " | ", lossFunc[2](X, y, x))

print("\n", "-" * 65)

print("\nRunning synthetic regression experiments...\n")

train_losses, test_losses = A1codes.synRegExperiments()

print("Train Losses: ")
print(train_losses)
print("\nTest Losses: ")
print(test_losses)

print("\n", "-" * 65)

# Find ccsData relative to this tester file.
assignment_folder = os.path.dirname(os.path.abspath(__file__))
dataset_folder = os.path.join(assignment_folder, "ccsData")

print("\nRunning CCS data preprocessing...")   
X ,y = A1codes.preprocessCCS(dataset_folder)
print(X.shape, y.shape)