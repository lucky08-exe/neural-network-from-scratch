inputs = [1, 2, 3]
weights = [0.2, 0.8, -0.5]
bias = 2

output = bias
for i in range(len(inputs)):
    output += inputs[i] * weights[i]

print(output)
