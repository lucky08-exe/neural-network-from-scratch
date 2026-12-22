import numpy as np  # noqa: I001
from data import ReLU, X_train, Y_train, X_dev, Y_dev, softmax

alpha = 0.01
batch_size = 64
epochs = 10

W1 = np.random.randn(10, 784) * 0.01
b1 = np.zeros((10, 1))
W2 = np.random.randn(10, 10) * 0.01
b2 = np.zeros((10, 1))


def forward_pass(X):
    A1 = W1 @ X + b1
    Z1 = ReLU(A1)
    A2 = W2 @ Z1 + b2
    Z2 = softmax(A2)

    return A1, Z1, Z2


def accuracy(X, Y):
    _, _, Z2 = forward_pass(X)
    predictions = np.argmax(Z2, axis=0)
    return np.mean(predictions == Y) * 100


def train_batch(X, Y):
    global W1, b1, W2, b2

    m = X.shape[1]

    # Convert labels to one-hot encoding
    onehot = np.eye(10)[Y].T

    # Forward pass
    A1, Z1, Z2 = forward_pass(X)

    # Calculate loss
    loss = -np.sum(onehot * np.log(Z2 + 1e-9)) / m

    # Backpropagation
    dZ2 = (Z2 - onehot) / m
    dW2 = dZ2 @ Z1.T

    dA1 = W2.T @ dZ2
    dZ1 = dA1 * (A1 > 0)
    dW1 = dZ1 @ X.T

    db2 = np.sum(dZ2, axis=1, keepdims=True)
    db1 = np.sum(dZ1, axis=1, keepdims=True)

    # Update weights and biases
    W1 -= alpha * dW1
    b1 -= alpha * db1
    W2 -= alpha * dW2
    b2 -= alpha * db2

    return loss


def train(X_train, Y_train):
    num_samples = X_train.shape[1]

    for epoch in range(epochs):
        permutation = np.random.permutation(num_samples)

        X_shuffled = X_train[:, permutation]
        Y_shuffled = Y_train[permutation]

        total_loss = 0

        for start in range(0, num_samples, batch_size):
            end = start + batch_size

            # Extract batch
            X_batch = X_shuffled[:, start:end]
            Y_batch = Y_shuffled[start:end]

            # Train on batch
            loss = train_batch(X_batch, Y_batch)

            total_loss += loss * X_batch.shape[1]

        avg_loss = total_loss / num_samples

        train_acc = accuracy(X_train, Y_train)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Train Accuracy: {train_acc:.2f}% | "
        )


def test(X_test, Y_test):
    _, _, Z2 = forward_pass(X_test)

    predictions = np.argmax(Z2, axis=0)

    accuracy = np.mean(predictions == Y_test) * 100

    print(f"Test Accuracy: {accuracy:.2f}%")


train(X_train, Y_train)
test(X_dev, Y_dev)
