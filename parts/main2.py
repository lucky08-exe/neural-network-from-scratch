import numpy as np
import pandas as pd

data = pd.read_csv("train.csv")
data_train = np.array(data)
m, n = data.shape

Y_train = data_train[:, 0]
X_train = data_train[:, 1:]

print(data_train.shape)
print(Y_train.shape)
print(X_train.shape)


def init_params():
    W1 = np.random.randn(10, 784)
    b1 = np.random.randn(10, 1)
    W2 = np.random.randn(10, 10)
    b2 = np.random.randn(10, 1)
    return W1, b1, W2, b2


def ReLU(Z):
    return np.maximum(0, Z)


def softmax(Z):
    exp = np.exp(Z)
    return exp / np.sum(exp, axis=0, keepdims=True)


def forward_pass(W1, b1, W2, b2, X):
    Z1 = W1.dot(X, W1) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2
