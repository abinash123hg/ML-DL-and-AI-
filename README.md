# ML, Deep Learning & AI — Daily Learning Repository

A practical, day-by-day learning journal following two separate tracks:

1. **45-Day ML + DL Plan** — machine learning fundamentals and PyTorch practice.
2. **AI Roadmap** — neural networks, attention and Transformers.

Each day contains concepts, practical tasks, code direction and a checkpoint. The two tracks are kept separate so their day numbers are not confused.

## Progress

| Day | 45-Day ML + DL track | AI Roadmap |
|---|---|---|
| 01 | NumPy, Pandas, vectors, matrix multiplication; PyTorch tensors | Python/NumPy, arrays, matrix multiplication, tiny linear model |
| 02 | EDA, plots, derivatives, chain rule, autograd | Perceptron and MLP |
| 03 | Linear regression, gradient descent, PyTorch training loop | Loss, derivatives and gradient descent |
| 04 | Splits, leakage, overfitting, Dataset/DataLoader | Attention: Q, K, V |
| 05 | Multiple regression and metrics; loss functions | Transformer blocks: multi-head attention, FFN, residuals, LayerNorm |
| 06 | Logistic regression; sigmoid neuron | Build a Transformer input-to-output notebook |
| 07 | House-price regression project; compare sklearn and PyTorch | Review the Transformer pipeline and explain it |

## Suggested setup

Python 3.10+ is recommended. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

For PyTorch GPU support, install the build matching your CUDA setup from the official PyTorch selector. CPU works for the small examples in this repository.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── code/
│   ├── README.md
│   ├── day-01.py
│   ├── day-02.py
│   ├── day-03.py
│   ├── day-04.py
│   ├── day-05.py
│   ├── day-06.py
│   └── day-07.py
└── days/
    ├── day-01.md
    ├── day-02.md
    ├── day-03.md
    ├── day-04.md
    ├── day-05.md
    ├── day-06.md
    └── day-07.md
```

## Run the code

Standalone Python examples for Days 1–7 are in the `code/` folder. Install the dependencies with `python -m pip install -r requirements.txt`, then run a day from the repository root, for example `python code/day-01.py`. See [`code/README.md`](code/README.md) for details.

## Important dataset note

The Day 7 house-price project uses a small **synthetic educational dataset** unless you replace it with a real dataset. Its predictions are for learning the workflow, not for estimating actual market prices.

## Learning routine

- Read the concept before running the code.
- Run each code cell yourself and inspect the output.
- Change one parameter and observe what changes.
- Complete the checkpoint without copying the explanation.
- Add your own observations as you progress.

**Current published coverage: Days 1–7.**