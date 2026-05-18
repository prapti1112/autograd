"""
Demo: Basic Operations and Gradient Verification
This script demonstrates basic tensor operations and verifies gradients against numerical differentiation.
"""

import numpy as np
from tensor import Tensor, randn

def numerical_gradient(func, x, h=1e-5):
    """Computes numerical gradient for verification."""
    # func should take a numpy array and return a scalar
    fx = func(x)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        old_val = x[idx]
        
        x[idx] = old_val + h
        fxph = func(x)
        
        x[idx] = old_val - h
        fxmh = func(x)
        
        x[idx] = old_val # restore
        
        grad[idx] = (fxph - fxmh) / (2 * h)
        it.iternext()
    return grad

print("--- Demo 1: Basic Addition and Multiplication ---")
a = Tensor([1.0, 2.0, 3.0], label='a')
b = Tensor([4.0, 5.0, 6.0], label='b')

c = a + b
d = a * b
e = c * d

# Backprop
e.backward()

print(f"a: {a.data}, grad: {a.grad}")
print(f"b: {b.data}, grad: {b.grad}")
print(f"c = a+b: {c.data}")
print(f"d = a*b: {d.data}")
print(f"e = c*d: {e.data}")

print("\n--- Demo 2: Matrix Multiplication ---")
# Create two random matrices
np.random.seed(42)
X_data = np.random.randn(3, 4)
W_data = np.random.randn(4, 2)

X = Tensor(X_data, label='X')
W = Tensor(W_data, label='W')

Y = X @ W
loss = Y.sum() # Sum to make it a scalar

loss.backward()

print(f"X shape: {X.shape}, W shape: {W.shape}")
print(f"Y shape: {Y.shape}")
print(f"Loss: {loss.data}")
print(f"Gradient of X (first row): {X.grad[0]}")
print(f"Gradient of W (first col): {W.grad[:, 0]}")

# Verify MatMul gradient numerically for a single element
def loss_func_x(x_np):
    t_x = Tensor(x_np)
    t_w = Tensor(W_data)
    return (t_x @ t_w).sum().data

num_grad_x = numerical_gradient(loss_func_x, X_data)
print(f"\nNumerical Grad X (first row): {num_grad_x[0]}")
print(f"Analytical Grad X (first row): {X.grad[0]}")
print(f"Match? {np.allclose(num_grad_x, X.grad)}")

print("\n--- Demo 3: ReLU and Broadcasting ---")
x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0], label='x')
y = x.relu()
loss = y.sum()

loss.backward()
print(f"x: {x.data}")
print(f"y = ReLU(x): {y.data}")
print(f"Grad of x: {x.grad}")
# Expected grad: [0, 0, 0, 1, 1] (technically 0 at 0.0 depends on implementation, here it's 0)

print("\n--- Demo 4: Mean and Sum Reductions ---")
a = Tensor([[1.0, 2.0], [3.0, 4.0]], label='a')
b = a.mean()
b.backward()
print(f"a: \n{a.data}")
print(f"Mean: {b.data}")
print(f"Grad of a (should be 1/4 everywhere): \n{a.grad}")

c = Tensor([[1.0, 2.0], [3.0, 4.0]], label='c')
d = c.sum(axis=0) # Sum over rows
# To backprop through a non-scalar result, we implicitly sum the gradients
# But here let's just check the shape propagation if we did d.sum().backward()
loss_d = d.sum()
loss_d.backward()
print(f"c: \n{c.data}")
print(f"Sum axis=0: {d.data}")
print(f"Grad of c (should be 1s): \n{c.grad}")

print("\nAll demos completed successfully!")
