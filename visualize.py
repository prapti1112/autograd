"""
Graph Visualization Utility.
Uses Graphviz to visualize the computation graph of a Tensor.
"""

import os
from tensor import Tensor

def trace(root):
    """Returns a set of all nodes reachable from root."""
    nodes, edges = set(), set()
    
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    
    build(root)
    return nodes, edges

def draw_dot(root, format='png', out_fname='graph'):
    """
    Draws the computation graph of the given root Tensor.
    
    Args:
        root: The root Tensor of the graph.
        format: The output format (e.g., 'png', 'pdf', 'svg').
        out_fname: The output filename (without extension).
    """
    try:
        from graphviz import Digraph
    except ImportError:
        print("Error: graphviz package not found. Please install it via `pip install graphviz`.")
        print("You also need to install the system package: `sudo apt-get install graphviz` (Linux) or `brew install graphviz` (Mac).")
        return

    dot = Digraph(format=format, graph_attr={'rankdir': 'TB'}) # TB = Top to Bottom
    
    nodes, edges = trace(root)
    
    for n in nodes:
        uid = id(n)
        
        # Create label with data and grad
        # Format numbers nicely
        if n.data.shape == ():
            data_str = f"{n.data.item():.4f}"
        else:
            data_str = f"shape={n.data.shape}"
            
        if n.grad.shape == ():
            grad_str = f"{n.grad.item():.4f}"
        else:
            grad_str = f"shape={n.grad.shape}"
            
        label = f"{n.label if n.label else ''} | data: {data_str} | grad: {grad_str}"
        
        # Node style
        dot.node(name=str(uid), label=label, shape='record')
        
        # Color code based on operation type?
        # For now, keep it simple
        
    for n1, n2 in edges:
        # Edge from n1 to n2
        dot.edge(str(id(n1)), str(id(n2)))
        
    # Render
    file_path = dot.render(out_fname, cleanup=True)
    print(f"Graph saved to {file_path}")
    return file_path

if __name__ == "__main__":
    # Simple test
    print("--- Generating Sample Graph ---")
    a = Tensor([1.0, 2.0], label='a')
    b = Tensor([3.0, 4.0], label='b')
    c = a + b
    d = a * b
    e = c * d
    e.label = 'e'
    
    # Generate dot file
    draw_dot(e, format='svg', out_fname='demo_graph')
    print("Check 'demo_graph.svg' in the current directory.")
