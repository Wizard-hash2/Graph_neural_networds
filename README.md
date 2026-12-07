## CURRENTLY WORKING ON IT FEEL FREE TO COME AND CHECK AFTER 3-4 WEEKS

in this repo we shall cover:

An introduction to graph data and how it can be represented for use in deep neural networks

An explanation of graph convolutions, a major building block of common GNNs

A tutorial showing how to implement GNNs for molecular property prediction using PyTorch Geometric

An overview of methods at the cutting edge of the GNN field

GNNs have been applied in a variety of areas, including the following:
    
      Text classification (https://arxiv.org/abs/1710.10903)
      Recommender systems (https://arxiv.org/abs/1704.06803)
      Traffic forecasting (https://arxiv.org/abs/1707.01926)
      Drug discovery (https://arxiv.org/abs/1806.02473)

TYPES OF RAG: ![alt text](image.png)

https://www.youtube.com/watch?v=GXhBEj1ZtE8

https://www.youtube.com/watch?v=1DmNdMUbDkg

# intro to graph data
 
![alt text](image-1.png)

## Understanding graph convolutions
Understanding the Representation Power of Graph Neural Networks in Learning Graph Topology, by N. Dehmamy, A.-L. Barabasi, and R. Yu (https://arxiv.org/abs/1907.05008).

# understanding it for beginner might be hard, but check out
Here is the explanation of Graph Convolutions, structured by framework.

### 1. The "Little Child" Analogy: The Neighborhood Potluck

Imagine you are a detective trying to identify a person, not by looking at their face, but by looking at their **reputation in a neighborhood**.

In a traditional image (CNN), you recognize a "cat" by looking at a 3x3 grid of pixels. Whether that cat is in the top-left or bottom-right corner of the photo, the pattern of pixels is the same.

In a **Graph**, you don't have a grid. You have a messy social network. To understand a specific person (Node A), you can't just look at their "pixels." You have to look at their **friends** (the nodes connected to them).

**The Convolution is the "Potluck":**
*   To understand Person A, you invite their friends over.
*   Each friend brings a dish representing their personality (their data).
*   Person A mixes these dishes together to update their own understanding of the world.
*   **The Magic:** It doesn't matter if Person B is listed first or last on the guest list (the order of the rows in the matrix). The potluck tastes the same. The result is the same regardless of how you organize the table. This is **Permutation Invariance**.

### 2. The Logical Core (The "Why")

**The Problem with Traditional AI on Graphs:**
Traditional Deep Learning (like standard Neural Networks) expects data to be fixed and orderly.
*   **Images** are orderly grids (2D matrices).
*   **Text** is orderly sequences (1D lists of words).

**Graphs are chaotic.** They are irregular.
1.  **Variable Sizes:** One graph might have 10 nodes; another might have 10 million. A standard neural network has a fixed number of inputs, so it breaks when the graph size changes.
2.  **No Order:** In an image, pixel (0,0) is always the top-left. In a graph, does Node A come before Node B? There is no natural "first" or "second." If you shuffle the list of nodes, the graph *looks* different on paper (the matrix looks scrambled), but the social structure is identical.

**How Graph Convolutions Fix This:**
Graph Convolutions solve this by making the logic **local and relational** rather than **positional**.
*   Instead of asking "What is at position X?", it asks "What are my neighbors?"
*   It aggregates information from neighbors to update a node's state.
*   Because it only cares about *connections* (edges) and not *positions* (indices), it naturally handles graphs of any size and any node ordering.

### 3. The Math (Simplified but Precise)

The core formula for a Graph Convolution layer (simplified) looks like this:

$$H^{(l+1)} = \sigma(\tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)})$$

Let’s break this down using our **Potluck Analogy**:

1.  **$\tilde{A}$ (The Adjacency Matrix):**
    *   **What it is:** A map of who knows whom.
    *   **In the Analogy:** This is the guest list. If A is connected to B, there is a "1" at that spot. It defines the **structural locality**.

2.  **$H^{(l)}$ (The Hidden State):**
    *   **What it is:** The current "features" or data of each node.
    *   **In the Analogy:** This is the "dish" each person is bringing. It contains their current information.

3.  **$\tilde{A} H^{(l)}$ (The Aggregation):**
    *   **What it is:** Matrix multiplication that sums up the features of neighbors for every node.
    *   **In the Analogy:** Person A looks at the dishes brought by their friends. They mix them together. Now Person A has a "super-dish" that represents the collective info of their neighborhood.

4.  **$\tilde{D}^{-\frac{1}{2}}$ (The Normalization):**
    *   **What it is:** A scaling factor based on the degree (number of connections) of nodes.
    *   **In the Analogy:** This prevents "popular" people from overpowering the potluck. If Person A has 1,000 friends, their mixed dish would be huge and drown out everyone else. This step scales the dish down so one person with many friends doesn't dominate the signal.

5.  **$W^{(l)}$ (The Weight Matrix):**
    *   **What it is:** The learnable parameters (the "recipe").
    *   **In the Analogy:** This is the chef's secret sauce. The network *learns* how much to trust certain neighbors over others. Maybe Person A cares more about their Boss than their Cousin. $W$ adjusts this importance.

6.  **$\sigma$ (The Activation Function):**
    *   **What it is:** A non-linear function (like ReLU).
    *   **In the Analogy:** This is the "cooking" step. You don't just mix raw ingredients; you cook them to create a new, complex flavor. It allows the model to learn complex patterns.

### 4. Key Takeaways

*   **Permutation Invariance is Key:** As shown in your image, reordering the nodes (Matrix 1 vs. Matrix 3) changes the look of the data but not the graph itself. Graph Convolutions must produce the same result regardless of this order.
*   **Local to Global:** Just like CNNs learn "edges" then "shapes" then "faces," Graph Convolutions learn about a node by looking at its immediate neighbors, then its neighbors' neighbors. Information spreads through the graph layer by layer.
*   **Size Agnostic:** Because the math relies on connections (adjacency) rather than fixed pixel grids, the same model can process a graph of 5 nodes or 5 million nodes.
*   **Structural Locality:** In a graph, "nearby" means "connected." A node is more influenced by its direct neighbors than by nodes far away in the network.


# Implementing a basic graph convolution
![alt text](image-2.png)
Neural Message Passing for Quantum Chemistry by Justin Gilmer and colleagues, 2017, https://arxiv.org/abs/1704.01212.![alt text](image-3.png)!
![alt text](image-4.png)
 Math Behind the Code
 where:

X
W
2
XW 
2
​
 : Transform features for messaging.
A
(
X
W
2
)
A(XW 
2
​
 ): Aggregate messages from neighbors.
X
W
1
XW 
1
​
 : Transform own features.
+
b
+b: Add bias.
