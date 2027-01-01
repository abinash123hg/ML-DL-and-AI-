# Day 1 — Foundations

## Track A: 45-Day ML + DL Plan

### ML: Python data tools, vectors and matrices

- NumPy stores numerical data in arrays and supports fast vectorised operations.
- Pandas provides labelled tables through DataFrames.
- A vector is a one-dimensional array. A matrix is a two-dimensional array.
- The dot product multiplies matching vector elements and adds the results.
- Matrix multiplication combines rows of the first matrix with columns of the second. The inner dimensions must match.

```python
import numpy as np
import pandas as pd

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print("Dot product:", np.dot(a, b))

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("Matrix product:\n", A @ B)

df = pd.DataFrame({"hours": [2, 3, 4], "score": [60, 72, 85]})
print(df.head())
print(df.info())
print(df.isnull().sum())
```

### DL: PyTorch tensors

A tensor is the main data structure used by PyTorch. It can be a scalar, vector, matrix or higher-dimensional array. Shape describes its dimensions.

```python
import torch

x = torch.tensor([[1., 2.], [3., 4.]])
print(x)
print("Shape:", x.shape)
print("Reshaped:", x.reshape(4))
print("Ones:", torch.ones((2, 3)))
print("Column sums:", x.sum(dim=0))
```

Broadcasting allows compatible shapes to participate in an operation without manually copying values.

### Day 1 checkpoint

1. Explain the difference between a vector and a matrix.
2. Why must matrix multiplication dimensions match?
3. What does a tensor's shape tell you?
4. Run the examples and inspect every output.

### Useful library functions

`np.array()`, `np.zeros()`, `np.reshape()`, `np.dot()`, `pd.read_csv()`, `df.head()`, `df.info()`.

## Track B: AI Roadmap

### Python + NumPy and a tiny linear model

A simple linear model computes:

`y = Xw + b`

Here, `X` is the input, `w` is a weight and `b` is a bias.

```python
import numpy as np

X = np.array([[1.0], [2.0], [3.0]])
w = np.array([2.0])
b = 1.0

predictions = X @ w + b
print(predictions)  # [3., 5., 7.]
```

### AI checkpoint

Explain what the weight and bias do, and calculate the output for input `4` by hand.