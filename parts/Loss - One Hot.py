import numpy as np

# probablities for last layer neuron, for N=3 number of elemts
softmax_outputs = np.array([[0.7, 0.1, 0.2], [0.1, 0.5, 0.4], [0.02, 0.9, 0.08]])
# Labels for each sample item of which position holds correct value
targets = [0, 1, 1]
n = len(softmax_outputs[0])  # no of elements at output layer of NN

onehot = []
for i in targets:
    l1 = [0] * n
    l1[i] = 1
    onehot.append(l1)

probablities = np.sum(onehot * softmax_outputs, axis=1)
loss = -np.log(probablities)
total = np.mean(loss)

print(probablities)
print(loss)
print(total)
