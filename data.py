import numpy as np
import pandas as pd

data = pd.read_csv("train.csv")
data = np.array(data)
m, n = data.shape

np.random.shuffle(data)

# Split into dev and training sets
data_dev = data[0:1000].T
data_train = data[1000:m].T

Y_dev = data_dev[0]
X_dev = data_dev[1:n] / 255

Y_train = data_train[0]
X_train = data_train[1:n] / 255


def ReLU(Z):
    return np.maximum(0, Z)


def softmax(Z):
    exp = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return exp / np.sum(exp, axis=0, keepdims=True)
