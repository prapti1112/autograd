"""
Demo: Training an MLP with Graph Visualization.
This script trains a small network and saves visualizations of the graph at different stages.
"""

import numpy as np
from tensor import Tensor, randn
from visualize import draw_dot

class Layer:
    def __init__(self, nin, nout):
        self.W = Tensor(np.random.randn(nin, nout) * np.sqrt(2.0 / (nin + nout)))
        self.b = Tensor(np.zeros((1, nout)))
        
    def __call__(self, x):
        return (x @ self.W) + self.b
    
    def parameters(self):
        return [self.W, self.b]

class MLP:
    def __init__(self, layer_sizes):
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            self.layers.append(Layer(layer_sizes[i], layer_sizes[i+1]))
            
    def __call__(self, x):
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

def main():
    print("--- MLP Training with Visualization ---")
    
    # Simple dataset: 2 samples to keep graph readable
    X_data = np.array([
        [0.5, 0.2],
        [0.9, 0.1]
    ])
    Y_data = np.array([
        [1.0],
        [0.0]
    ])
    
    X = Tensor(X_data, label='X')
    Y = Tensor(Y_data, label='Y')
    
    # Tiny network: 2 -> 3 -> 1
    np.random.seed(42)
    model = MLP([2, 3, 1])
    
    # Forward pass
    y_pred = model(X)
    diff = y_pred - Y
    loss = (diff * diff).mean()
    loss.label = 'Loss'
    
    print(f"Initial Loss: {loss.data.item():.4f}")
    
    # Visualize the graph BEFORE backprop
    print("Saving graph before backprop...")
    draw_dot(loss, format='svg', out_fname='graph_before_backprop')
    
    # Backward pass
    for p in model.parameters():
        p.zero_grad()
        
    loss.backward()
    
    print(f"Gradient of W1 (first row): {model.layers[0].W.grad[0]}")
    
    # Visualize the graph AFTER backprop (gradients are now populated)
    print("Saving graph after backprop...")
    draw_dot(loss, format='svg', out_fname='graph_after_backprop')
    
    # One step of optimization
    lr = 0.01
    for p in model.parameters():
        p.data -= lr * p.grad
        
    # Forward pass again
    y_pred_new = model(X)
    loss_new = ((y_pred_new - Y) ** 2).mean()
    loss_new.label = 'Loss_Step2'
    
    print(f"Loss after 1 step: {loss_new.data.item():.4f}")
    
    print("\nVisualization files created:")
    print("  - graph_before_backprop.svg")
    print("  - graph_after_backprop.svg")
    print("\nOpen these files to see the computation graph structure!")

if __name__ == "__main__":
    main()
