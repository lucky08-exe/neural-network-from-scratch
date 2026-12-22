# Cross Categorical Entropy formula
import numpy as np

a2 = [0.7, 0.1, 0.2]
target_output = [1, 0, 0]

loss = 0
for i in range(a2):
    loss -= np.log(target_output[i] * a2[i])
