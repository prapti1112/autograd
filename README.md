# AutoGrad Tensor Engine

A from-scratch implementation of a dynamic computation graph tensor engine with automatic differentiation, inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd). This project extends the original scalar-based approach to support **tensor operations** with NumPy backend, broadcasting, and reduction operations—mimicking the behavior of PyTorch and PaddlePaddle.

## 🎯 Learning Goals

This project is designed for deep understanding of:
- **Automatic Differentiation**: How gradients flow through computational graphs
- **Dynamic Graph Construction**: Building graphs on-the-fly during forward pass
- **Backpropagation Algorithm**: Reverse-mode autodiff via topological sorting
- **Broadcasting Semantics**: Handling gradient shapes when arrays are broadcast
- **Neural Network Training**: Building and training MLPs from first principles

## 🏗️ Architecture

### Core Design Decisions

| Aspect | Decision | Rationale |
|--------|----------|-----------|
| **Data Structure** | Tensor (NumPy arrays) | Supports vectorized operations like PyTorch |
| **Graph Type** | Dynamic | Created per forward pass, freed after backward; easier debugging |
| **Gradient Handling** | Accumulation (`grad +=`) | Matches PyTorch; supports batch splitting, RNNs |
| **API Style** | Hybrid | Operator overloading (`+`, `*`, `@`) + methods (`.sum()`, `.relu()`) |
| **Graph Tracking** | Explicit `_prev` and `_op` | Transparent parent tracking for educational clarity |
| **Traversal** | Reverse Topological Sort (DFS) | Ensures children processed before parents in backprop |

### The Tensor Class

Each `Tensor` wraps a NumPy array and tracks:
- `data`: The underlying NumPy array
- `grad`: Gradient array (same shape as `data`, initialized to zeros)
- `_prev`: Set of parent tensors that created this node
- `_op`: String label of the operation that created this node (e.g., `'+', '*', '@'`)
- `_backward`: Function that computes gradients for parents
- `label`: Optional human-readable name for visualization

```python
class Tensor:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data, dtype=np.float64)
        self._prev = set(_children)  # Parents in the graph
        self._op = _op               # Operation that created this node
        self.label = label
        self._backward = lambda: None
```

## 🔧 Key Concepts

### 1. Broadcasting and `_unbroadcast`

When operations involve arrays of different shapes (e.g., adding a scalar to a matrix), NumPy broadcasts the smaller array. During backpropagation, we must "unbroadcast" gradients to match the original input shape.

```python
@staticmethod
def _unbroadcast(grad, shape):
    """
    Sums gradients over axes that were broadcasted during forward pass.

    Example: If (3,1) was broadcast to (3,4) during forward,
    the gradient of shape (3,4) must be summed over axis 1 to get (3,1).
    """
    if grad.shape == shape:
        return grad

    # Sum over dimensions where original was 1 but grad is > 1
    axis_to_sum = []
    for i in range(len(shape)):
        if shape[i] == 1 and grad.shape[i] > 1:
            axis_to_sum.append(i)

    if axis_to_sum:
        grad = grad.sum(axis=tuple(axis_to_sum), keepdims=True)

    # Broadcast to final shape (handles reduction ops like sum/mean)
    return np.broadcast_to(grad, shape).copy()
```

### 2. Topological Sort

Before backpropagation, we must order nodes so that children are processed before parents. We use Depth-First Search (DFS) with post-order traversal:

```python
def _topological_sort(self) -> list:
    """Returns nodes in reverse topological order (leaves first, root last)."""
    visited = set()
    topo_order = []

    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo_order.append(v)  # Post-order: add after visiting children

    build_topo(self)
    return topo_order
```

### 3. Backward Pass

The `backward()` method:
1. Initializes `self.grad = 1.0` (identity for chain rule)
2. Gets topological ordering of all nodes
3. Iterates in **reverse** order (root → leaves), calling each node's `_backward()`
4. Each `_backward()` accumulates gradients into its parents using `+=`

```python
def backward(self):
    # Initialize gradient of output to 1.0
    self.grad = np.ones_like(self.data) if self.data.shape != () else np.array(1.0)

    # Get nodes in topological order
    topo_order = self._topological_sort()

    # Backpropagate in reverse order (output → inputs)
    for node in reversed(topo_order):
        node._backward()
```

### 4. Gradient Accumulation

Gradients accumulate across multiple backward passes. This is essential for:
- **Batch splitting**: Process large batches in chunks
- **RNNs**: Same weights used at multiple timesteps
- **Multi-loss training**: Multiple loss functions sharing parameters

⚠️ **Important**: Always call `zero_grad()` before each new forward pass!

```python
def zero_grad(self):
    """Resets gradients to zero."""
    self.grad = np.zeros_like(self.data)
```

## 📦 Supported Operations

| Category | Operations | Notes |
|----------|------------|-------|
| **Element-wise Binary** | `+`, `-`, `*`, `/` | Full broadcasting support |
| **Matrix Multiplication** | `@` (matmul) | 2D tensors only (currently) |
| **Power** | `**` (scalar exponent) | e.g., `x ** 2` |
| **Activation** | `.relu()` | More coming soon |
| **Reduction** | `.sum()`, `.mean()` | Supports `axis` and `keepdims` |
| **Transpose** | `.T` | 2D tensors |

## 🚀 Quick Start

### Installation

Requires NumPy and Graphviz (for visualization):

```bash
pip install numpy graphviz
# On Linux: sudo apt-get install graphviz
# On Mac: brew install graphviz
```

### Basic Usage

```python
from tensor import Tensor, randn

# Create tensors
a = Tensor([1.0, 2.0, 3.0], label='a')
b = Tensor([4.0, 5.0, 6.0], label='b')

# Build computation graph
c = a + b
d = a * b
e = c * d

# Backpropagate
e.backward()

print(f"a.grad: {a.grad}")
print(f"b.grad: {b.grad}")
```

### Matrix Multiplication

```python
import numpy as np
from tensor import Tensor

X = Tensor(np.random.randn(3, 4), label='X')
W = Tensor(np.random.randn(4, 2), label='W')

Y = X @ W  # Shape: (3, 2)
loss = Y.sum()

loss.backward()

print(f"dL/dX shape: {X.grad.shape}")  # (3, 4)
print(f"dL/dW shape: {W.grad.shape}")  # (4, 2)
```

### Training an MLP

See `demo_mlp.py` for a complete example training on the XOR problem:

```python
from tensor import Tensor
import numpy as np

# Define a simple layer
class Layer:
    def __init__(self, nin, nout):
        self.W = Tensor(np.random.randn(nin, nout))
        self.b = Tensor(np.zeros((1, nout)))

    def __call__(self, x):
        return (x @ self.W) + self.b

# Create network
model = [Layer(2, 4), Layer(4, 1)]

# Training loop
for epoch in range(100):
    # Forward
    x = Tensor(X_data)
    y = Tensor(Y_data)

    h = model[0](x).relu()
    y_pred = model[1](h)

    loss = ((y_pred - y) ** 2).mean()

    # Backward
    for p in model[0].parameters() + model[1].parameters():
        p.zero_grad()

    loss.backward()

    # SGD update
    lr = 0.1
    for p in model[0].parameters() + model[1].parameters():
        p.data -= lr * p.grad
```

## 📊 Visualization

The engine includes a Graphviz-based visualizer to inspect computation graphs:

```python
from tensor import Tensor
from visualize import draw_dot

a = Tensor([1.0, 2.0], label='a')
b = Tensor([3.0, 4.0], label='b')
c = a + b
d = a * b
e = c * d
e.label = 'output'

# Save graph as SVG
draw_dot(e, format='svg', out_fname='my_graph')
```

This generates `my_graph.svg` showing:
- All nodes with their data and gradient shapes
- Edges representing dependencies
- Operation labels

Example graphs are included:
- `graph_before_backprop.svg`: Graph after forward pass (gradients are zero)
- `graph_after_backprop.svg`: Graph after backward pass (gradients populated)

## 📁 Project Structure

```
/workspace
├── tensor.py              # Core Tensor class with autodiff
├── visualize.py           # Graphviz-based graph visualization
├── demo_basic.py          # Tests all operations with numerical gradient verification
├── demo_mlp.py            # Trains MLP on XOR problem
├── demo_visualization.py  # Training demo with graph visualization
├── graph_before_backprop.svg  # Example: graph before backward pass
├── graph_after_backprop.svg   # Example: graph after backward pass
└── README.md              # This file
```

## ✅ Verification

All gradients are verified against **numerical differentiation**:

```python
def numerical_gradient(func, x, h=1e-5):
    """Computes gradient using finite differences."""
    fx = func(x)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        old_val = x[idx]

        x[idx] = old_val + h
        fxph = func(x)

        x[idx] = old_val - h
        fxmh = func(x)

        x[idx] = old_val
        grad[idx] = (fxph - fxmh) / (2 * h)
        it.iternext()
    return grad

# Verify analytical gradient matches numerical
assert np.allclose(analytical_grad, numerical_grad, rtol=1e-3)
```

Run `demo_basic.py` to see all tests pass ✓

## 🎓 Understanding Deeply

### Why Dynamic Graphs?

Despite overhead, dynamic graphs dominate research because:
1. **Native Python control flow**: `if`, `for`, `while` work naturally
2. **Imperative debugging**: Use `print()`, `pdb`, breakpoints anywhere
3. **Variable-length sequences**: Essential for NLP, speech, etc.

Modern frameworks (PyTorch 2.0+) compile dynamic graphs to static for production performance.

### Why Gradient Accumulation?

Instead of overwriting gradients, we accumulate (`grad +=`) because:
- A tensor may be used by **multiple children** in the graph
- Each child contributes to the total gradient via chain rule
- Enables advanced patterns like batch splitting and RNNs

### The `_unbroadcast` Pattern

This is critical for correctness:

**Forward**: `(3, 1) + (3, 4) → (3, 4)` (scalar column broadcasted)
**Backward**: `grad (3, 4) → sum over axis 1 → (3, 1)`

Without proper unbroadcasting, shape mismatches occur and gradients are mathematically wrong.

## 🔮 Future Extensions

Potential enhancements:
- [ ] More activation functions (Sigmoid, Tanh, GELU, Softmax)
- [ ] Convolutional layers
- [ ] Batch normalization
- [ ] Optimizers (Adam, RMSprop)
- [ ] GPU support via CuPy backend
- [ ] Automatic batch size tuning based on memory
- [ ] Mixed precision training
- [ ] Serialization (save/load models)

## 📚 References

- [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd) - Original scalar engine
- [PyTorch Autograd Documentation](https://pytorch.org/docs/stable/autograd.html)
- [CS231n: Backpropagation Notes](http://cs231n.github.io/optimization-2/)
- [Numerical Differentiation](https://en.wikipedia.org/wiki/Numerical_differentiation)

## 🤝 Contributing

This is an educational project. Feel free to:
- Add new operations
- Improve visualization
- Write more demos
- Optimize performance

## 📄 License

MIT License - See LICENSE file for details.

---

Built with ❤️ for learning automatic differentiation from first principles.