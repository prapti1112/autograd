"""
Demo: Building a Multi-Layer Perceptron (MLP) from scratch using our Tensor engine.
This script trains a simple neural network on a toy dataset (XOR problem).
"""

import numpy as np
from tensor import Tensor, randn

class Layer:
    def __init__(self, nin, nout):
        # Initialize weights and biases
        # Xavier/Glorot initialization for better convergence
        self.W = Tensor(np.random.randn(nin, nout) * np.sqrt(2.0 / (nin + nout)))
        # Bias should be (1, nout) for proper broadcasting with (batch, nout)
        self.b = Tensor(np.zeros((1, nout)))
        
    def __call__(self, x):
        # Forward pass: x @ W + b
        return (x @ self.W) + self.b
    
    def parameters(self):
        return [self.W, self.b]

class MLP:
    def __init__(self, layer_sizes):
        # layer_sizes: e.g., [2, 4, 1] means 2 inputs, hidden layer of 4, 1 output
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Layer(layer_sizes[i], layer_sizes[i+1]))
            
    def __call__(self, x):
        # Forward pass through all layers
        # Apply ReLU to all layers except the last one
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = x.relu()
        return x
    
    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

def train_mlp():
    print("--- Training MLP on XOR Problem ---")
    
    # XOR Dataset
    # Inputs: [0,0], [0,1], [1,0], [1,1]
    # Outputs: 0, 1, 1, 0
    X_data = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0]
    ])
    
    Y_data = np.array([
        [0.0],
        [1.0],
        [1.0],
        [0.0]
    ])
    
    X = Tensor(X_data)
    Y = Tensor(Y_data)
    
    # Create Network: 2 inputs -> 4 hidden -> 1 output
    np.random.seed(1337)
    model = MLP([2, 4, 1])
    
    lr = 0.1
    epochs = 200
    
    for epoch in range(epochs):
        # Forward pass
        y_pred = model(X)
        
        # Loss: Mean Squared Error
        # MSE = mean((y_pred - y_true)^2)
        diff = y_pred - Y
        loss = (diff * diff).mean()
        
        # Backward pass
        # Zero gradients first
        for p in model.parameters():
            p.zero_grad()
            
        loss.backward()
        
        # Update weights (SGD)
        for p in model.parameters():
            p.data -= lr * p.grad
            
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Loss = {loss.data.item():.6f}")
            
    # Final Evaluation
    print("\n--- Final Predictions ---")
    y_pred = model(X)
    print(f"Inputs:\n{X_data}")
    print(f"True Labels:\n{Y_data.flatten()}")
    print(f"Predictions:\n{y_pred.data.flatten()}")
    print(f"Rounded Predictions:\n{np.round(y_pred.data.flatten())}")
    
    # Check accuracy
    correct = np.sum(np.round(y_pred.data.flatten()) == Y_data.flatten())
    total = len(Y_data)
    print(f"Accuracy: {correct}/{total}")

if __name__ == "__main__":
    train_mlp()
