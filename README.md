# MNIST Neural Network from Scratch (NumPy)

A small fully connected neural network that classifies handwritten digits from the MNIST dataset, implemented with **NumPy**. The project is an exercise in understanding the mechanics of neural networks: forward propagation, loss calculation, backpropagation, gradient descent, and mini-batch training—without TensorFlow or Keras.

## Results

From one run of the implementation:

| Metric | Result |
|---|---:|
| Epochs | 10 |
| Batch size | 64 |
| Learning rate | 0.01 |
| Final training loss | 0.3648 |
| Training accuracy | 89.87% |
| Held-out dev accuracy | 90.30% |

Results vary with random initialization and shuffling. The 1,000-image held-out split is used as a development/evaluation set; it is not the separate official Kaggle test CSV.

## Network

The model has one hidden layer:

```text
28 × 28 image (784 pixel values)
            |
            v
      Dense: 784 → 10
       ReLU activation
            |
            v
      Dense: 10 → 10
     Softmax probabilities
            |
            v
       Predicted digit
```

- **Input:** 784 normalized pixel values per image.
- **Hidden layer:** 10 neurons with ReLU.
- **Output layer:** 10 class probabilities, one for each digit `0`–`9`.
- **Loss:** categorical cross-entropy.
- **Optimization:** mini-batch gradient descent using backpropagation.

## Data preparation

The Kaggle `train.csv` file contains a label in the first column and 784 pixel values in the remaining columns.

The data is shuffled by row before splitting, so each image remains paired with its label. The first 1,000 rows are held out as a dev set, and the remaining rows are used for training. After transposing, images are stored as **columns**:

```text
X_train: (784, 41000)
Y_train: (41000,)

X_dev:   (784, 1000)
Y_dev:   (1000,)
```

Pixel values are divided by 255 to scale them from the range `0–255` to `0–1`.

## Training workflow

For each epoch, the code:

1. Shuffles the training sample indices.
2. Takes 64 images and their matching labels for each mini-batch.
3. Runs forward propagation to calculate hidden activations and output probabilities.
4. Calculates categorical cross-entropy loss.
5. Backpropagates gradients through Softmax/cross-entropy and ReLU.
6. Updates the weights and biases using gradient descent.
7. Reports epoch loss and training accuracy.

After training, the `test()` function runs a forward pass on the held-out dev data, compares predicted labels with the true labels, and reports accuracy. It **does not update the weights**.

## Core equations

For a batch of input images `X`:

```text
A1 = W1 @ X + b1
Z1 = ReLU(A1)

A2 = W2 @ Z1 + b2
Z2 = Softmax(A2)
```

`Z2` contains the predicted probability distribution over the ten digits for each image.

For one-hot encoded labels `Y` and batch size `m`:

```text
loss = -sum(Y * log(Z2)) / m

dZ2 = (Z2 - Y) / m
dW2 = dZ2 @ Z1.T
db2 = sum(dZ2, axis=1)

dZ1 = (W2.T @ dZ2) * (A1 > 0)
dW1 = dZ1 @ X.T
db1 = sum(dZ1, axis=1)
```

Each parameter is updated by subtracting the learning rate times its gradient:

```text
W = W - alpha * dW
b = b - alpha * db
```

## Example predictions

The images below are sample visualizations and prediction outputs from the companion instructional notebook. They illustrate the same idea of checking individual predictions; they are **not outputs from this repository's mini-batch model**.

### Sample 0 — incorrect

The notebook predicted `3`, while the correct label was `2`.

![Handwritten digit sample 0](assets/sample_0_wrong.png)

### Sample 1 — correct

The notebook predicted `1`, and the correct label was `1`.

![Handwritten digit sample 1](assets/sample_1_correct.png)

### Sample 2 — correct

The notebook predicted `4`, and the correct label was `4`.

![Handwritten digit sample 2](assets/sample_2_correct.png)

### Sample 3 — correct

The notebook predicted `2`, and the correct label was `2`.

![Handwritten digit sample 3](assets/sample_3_correct.png)

These individual examples make it possible to inspect a model's successes and mistakes instead of relying only on a single accuracy number.

## Files

- `data.py` — loads the CSV, shuffles and splits the data, normalizes pixels, and defines ReLU and Softmax.
- `main.py` — initializes parameters, performs forward propagation, calculates accuracy, trains mini-batches, and evaluates the held-out dev set.

## Requirements

- Python `>=3.12`
- [uv](https://docs.astral.sh/uv/) (manages `numpy` and `pandas` via `pyproject.toml` and `uv.lock`)

Install dependencies and run:

```bash
uv sync
uv run main.py
```

Place `train.csv` beside `data.py` before running.

## What this project demonstrates

- NumPy matrix operations and array shapes
- Forward propagation in a fully connected neural network
- ReLU and Softmax activations
- One-hot labels and categorical cross-entropy
- Backpropagation and gradient descent
- Mini-batch training and epoch-level metrics
- Held-out evaluation and visual inspection of predictions
