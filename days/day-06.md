# Day 6 — Logistic Regression and Transformer Build

## Track A: 45-Day ML + DL Plan

### ML: Logistic regression, sigmoid and log-loss

Logistic regression is a classification algorithm. It calculates a score `z = Xw + b`, then maps it to a probability with sigmoid:

`sigmoid(z) = 1 / (1 + exp(-z))`

For binary classification, a threshold such as 0.5 converts probabilities to class predictions. Log-loss penalises confident incorrect predictions.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

iris = load_iris()
X = iris.data
y = (iris.target == 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

weights = np.zeros(X_train.shape[1])
bias = 0.0
lr, epochs = 0.1, 1000

for epoch in range(epochs):
    probabilities = sigmoid(X_train @ weights + bias)
    eps = 1e-9
    loss = -np.mean(
        y_train * np.log(probabilities + eps)
        + (1 - y_train) * np.log(1 - probabilities + eps)
    )
    error = probabilities - y_train
    dw = X_train.T @ error / len(y_train)
    db = np.mean(error)
    weights -= lr * dw
    bias -= lr * db

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss={loss:.4f}")

test_probabilities = sigmoid(X_test @ weights + bias)
y_pred = (test_probabilities >= 0.5).astype(int)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Weights:", weights)
print("Bias:", bias)
```

### DL: A sigmoid neuron

A single neuron computes a weighted sum and applies sigmoid. This is the basic connection between logistic regression and a neural-network neuron.

```python
import torch
from torch import nn

neuron = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())
x = torch.randn(5, 4)
probabilities = neuron(x)
print(probabilities.shape)  # torch.Size([5, 1])
```

### Day 6 checkpoint

Explain why logistic regression is a classification method even though its name contains regression. Explain the role of sigmoid and the 0.5 threshold.

## Track B: AI Roadmap

### Build a Transformer input-to-output notebook

Create a notebook named `day06_transformer_input_to_output.ipynb`. Organise it into these stages:

1. Input sentence and tokenisation.
2. Token IDs and token embeddings.
3. Positional information.
4. Query, Key and Value projections.
5. Scaled dot-product self-attention.
6. Multi-head attention.
7. Feed-forward network.
8. Residual connections and LayerNorm.
9. Output projection to vocabulary logits.
10. Softmax probabilities.
11. Select or sample the next token.
12. Draw a diagram showing the full flow.

Keep this as a learning notebook: label tensor shapes and explain each stage. A small illustrative implementation is sufficient; do not claim it is a production language model.

### AI checkpoint

Trace one input through the stages and explain the difference between attention weights, vocabulary logits and softmax probabilities.