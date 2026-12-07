inputs = [1, 2, 3, 2.5]
n1_weights = [0.2, 0.8, -0.5, 1.0]
n1_bias = 2
n2_weights = [0.5, -0.91, 0.26, -0.5]
n2_bias = 0
n3_weights = [-0.26, -0.27, 0.17, 0.87]
n3_bias = 0


weights = [n1_weights, n2_weights, n3_weights]
biases = [n1_bias, n2_bias, n3_bias]

output_layer = []
for neuron_weights, neuron_bias in zip(weights, biases):
    output = 0
    for n_input, n_weight in zip(inputs, neuron_weights):
        output += n_input * n_weight
    output += neuron_bias
    output_layer.append(output)

print(output_layer)
