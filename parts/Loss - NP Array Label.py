# From targets list, i'th element values are picked up from output array
import numpy as np

# probablities for last layer neuron, for N=3 number of elemts
softmax_outputs = np.array([[0.7, 0.1, 0.2], [0.1, 0.5, 0.4], [0.02, 0.9, 0.08]])

# Labels for each sample item of which position holds correct value
targets = [0, 1, 1]

# [no of samples, indices of probabilties to compare it to]
probabilites = softmax_outputs[range(len(softmax_outputs)), targets]
losses = -np.log(probabilites)

print(probabilites)
print(losses)
