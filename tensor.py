import numpy as np
from typing import Tuple, Set, Optional, Callable
from collections import deque

class Tensor:
    """
    A dynamic graph Tensor implementation for automatic differentiation.
    Wraps a numpy array and tracks operations for backpropagation.
    """
    
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data, dtype=np.float64)
        
        # Internal graph attributes
        self._prev = set(_children)
        self._op = _op
        self.label = label
        
        # Hook for custom backward logic if needed (advanced)
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad}, op='{self._op}', label='{self.label}')"

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        
        out = Tensor(self.data + other.data, (self, other), '+')
        
        def _backward():
            # Gradient of addition is 1.0, so we just pass the gradient through.
            # We must handle broadcasting: if self was broadcasted, grad must be summed to match original shape.
            self.grad += self._unbroadcast(out.grad, self.data.shape)
            other.grad += self._unbroadcast(out.grad, other.data.shape)
        
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        
        out = Tensor(self.data * other.data, (self, other), '*')
        
        def _backward():
            # Chain rule: d(L)/d(self) = d(L)/d(out) * d(out)/d(self)
            # d(out)/d(self) = other.data
            self.grad += self._unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += self._unbroadcast(self.data * out.grad, other.data.shape)
        
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * (other ** -1.0)

    def __pow__(self, power):
        # Simplified for scalar power for now
        if not isinstance(power, (int, float)):
            raise NotImplementedError("Power must be a scalar")
            
        out = Tensor(self.data ** power, (self,), f'**{power}')
        
        def _backward():
            # d(x^p)/dx = p * x^(p-1)
            self.grad += self._unbroadcast((power * (self.data ** (power - 1))) * out.grad, self.data.shape)
        
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), 'ReLU')
        
        def _backward():
            # Gradient is 1 where x > 0, else 0
            mask = self.data > 0
            self.grad += self._unbroadcast(mask * out.grad, self.data.shape)
        
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), 'sum')
        
        def _backward():
            # Gradient of sum is 1, broadcasted to the shape of the input
            # We need to expand the gradient back to the original shape
            grad_shape = self.data.shape
            # Create an array of ones with the shape of the output gradient
            ones = np.ones_like(out.grad)
            # Broadcast ones to the original shape to simulate the reverse of sum
            # Actually, simpler: just broadcast the out.grad to self's shape
            # If axis was specified, we need to expand dims first if keepdims=False
            if axis is not None and not keepdims:
                # Expand dims to match the number of dimensions of self
                expanded_grad = out.grad
                # Convert axis to a list if it's an integer
                axes = [axis] if isinstance(axis, int) else axis
                # Sort axes in reverse order to insert dims correctly
                for ax in sorted(axes, reverse=True):
                    expanded_grad = np.expand_dims(expanded_grad, axis=ax)
                self.grad += expanded_grad
            else:
                self.grad += self._unbroadcast(out.grad, self.data.shape)
        
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        # Mean is Sum / N
        # We can implement this using existing ops or natively for efficiency
        # Let's do native for clarity on the gradient factor
        data = self.data
        n = data.size if axis is None else data.shape[axis] if isinstance(axis, int) else np.prod([data.shape[a] for a in axis])
        
        out = Tensor(data.mean(axis=axis, keepdims=keepdims), (self,), 'mean')
        
        def _backward():
            factor = 1.0 / n
            if axis is not None and not keepdims:
                expanded_grad = out.grad
                axes = [axis] if isinstance(axis, int) else axis
                for ax in sorted(axes, reverse=True):
                    expanded_grad = np.expand_dims(expanded_grad, axis=ax)
                self.grad += self._unbroadcast(expanded_grad * factor, self.data.shape)
            else:
                self.grad += self._unbroadcast(out.grad * factor, self.data.shape)
        
        out._backward = _backward
        return out

    def matmul(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise NotImplementedError("Matmul currently supports only 2D tensors")
            
        out = Tensor(self.data @ other.data, (self, other), '@')
        
        def _backward():
            # d(L)/d(A) = d(L)/d(C) @ B.T
            # d(L)/d(B) = A.T @ d(L)/d(C)
            self.grad += (out.grad @ other.data.T)
            other.grad += (self.data.T @ out.grad)
        
        out._backward = _backward
        return out

    def __matmul__(self, other):
        return self.matmul(other)

    @staticmethod
    def _unbroadcast(grad, shape):
        """
        Sums the gradient over axes that were broadcasted during the forward pass
        to match the original shape of the operand.
        
        This handles two cases:
        1. Broadcasting: where an operand was expanded to match another (e.g., (3,1) -> (3,4))
        2. Reduction: where the output is smaller than input (e.g., sum reduces (3,4) -> ())
        
        For reduction, we need to broadcast the grad back to the original shape.
        For broadcasting, we need to sum the grad over the broadcasted axes.
        """
        if grad.shape == shape:
            return grad
        
        # Handle scalar case separately
        if shape == ():
            # If target is scalar, just sum everything
            return np.array(grad.sum())
        
        # Start with the gradient
        result = grad
        
        # Step 1: Ensure same ndim by adding leading dimensions if needed
        if len(result.shape) < len(shape):
            leading_dims = len(shape) - len(result.shape)
            result = result.reshape((1,) * leading_dims + result.shape)
        
        # Step 2: Sum over broadcasted axes (where original was 1, but grad is > 1)
        axis_to_sum = []
        for i in range(len(shape)):
            if shape[i] == 1 and result.shape[i] > 1:
                axis_to_sum.append(i)
        
        if axis_to_sum:
            result = result.sum(axis=tuple(axis_to_sum), keepdims=True)
        
        # Step 3: Broadcast to final shape (handles reduction case where grad is smaller)
        # Use numpy broadcasting to expand to the target shape
        # First ensure we have the right number of dimensions
        if len(result.shape) != len(shape):
            # This shouldn't happen after step 1, but just in case
            leading_dims = len(shape) - len(result.shape)
            if leading_dims > 0:
                result = result.reshape((1,) * leading_dims + result.shape)
        
        # Now try to broadcast
        try:
            result = np.broadcast_to(result, shape).copy()
        except ValueError:
            # Fallback: manually tile if needed
            # This handles cases where shapes are compatible but broadcast_to fails
            result = np.ones(shape) * result
        
        return result.copy()

    def _topological_sort(self) -> list:
        """
        Performs a topological sort of the graph ending at self.
        Returns a list of tensors in reverse topological order (leaves first, self last).
        """
        visited = set()
        topo_order = []
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo_order.append(v)
        
        build_topo(self)
        return topo_order

    def backward(self):
        """
        Computes the gradient of self with respect to all leaves in the graph.
        Assumes self is a scalar (or the loss). If not, gradients are computed w.r.t each element.
        """
        # Initialize gradient of the output node to 1.0 (identity for chain rule)
        if self.data.shape != ():
            # If not a scalar, we assume we want gradient of sum(self) or similar
            # For standard backprop, usually called on a scalar loss.
            # If user calls .backward() on a non-scalar, we treat it as if it was summed.
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.array(1.0)
        
        # Get nodes in topological order
        topo_order = self._topological_sort()
        
        # Backpropagate: visit nodes in reverse topological order (from output to inputs)
        # Our topo_order returns [leaves ... root], so we reverse it to get [root ... leaves]
        for node in reversed(topo_order):
            node._backward()

    def zero_grad(self):
        """Resets gradients to zero."""
        self.grad = np.zeros_like(self.data)

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        """Returns the transpose of the tensor."""
        out = Tensor(self.data.T, (self,), 'T')
        def _backward():
            self.grad += out.grad.T
        out._backward = _backward
        return out

# Helper function to create a tensor of ones/zeros/random if needed later
def ones(shape):
    return Tensor(np.ones(shape))

def zeros(shape):
    return Tensor(np.zeros(shape))

def randn(shape):
    return Tensor(np.random.randn(*shape))
 