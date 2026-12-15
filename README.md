# Graph Neural Networks: Theory and Practical Implementations

This repository is a hands-on technical notebook collection for learning graph representation learning and graph neural networks (GNNs). It progresses from graph data structures and message passing to batched graph training and edge-aware molecular property regression.

The repository contains no application package or Python source module; its implementations and demonstrations live in Jupyter notebooks.

## Learning path

```text
Graph representation
        |
        v
Adjacency matrix + node features
        |
        v
Local message passing / graph convolution
        |
        v
Layer stacking + nonlinear activation
        |
        v
Graph-level pooling
        |
        v
Graph classification or molecular regression
```

## Repository contents

| File | Purpose | Main technologies |
|---|---|---|
| [`impl_graph_conv.ipynb`](impl_graph_conv.ipynb) | Builds a small NetworkX graph, one-hot encodes node colors, implements a basic convolution in PyTorch, and demonstrates batching by combining several graphs | NetworkX, NumPy, PyTorch |
| [`node_network_pytorch.ipynb`](node_network_pytorch.ipynb) | Parallel implementation of the from-scratch graph convolution and manual batch pooling workflow | NetworkX, NumPy, PyTorch |
| [`pytorch_geometric_gnn.ipynb`](pytorch_geometric_gnn.ipynb) | Loads QM9 molecules and trains an `NNConv` network to predict one target property from molecular structure | PyTorch Geometric, PyTorch, NumPy, QM9 |

## Graph data model

A graph is represented by:

$$
G=(V,E)
$$

- **Nodes** $V$ represent entities such as atoms or people.
- **Edges** $E$ represent relationships or bonds.
- **Node features** $X\in\mathbb{R}^{N\times F}$ describe $N$ nodes with $F$ attributes.
- **Adjacency** $A\in\mathbb{R}^{N\times N}$ records connectivity.

The tutorial graph uses node colors as categorical features. [`impl_graph_conv.ipynb`](impl_graph_conv.ipynb) constructs each three-dimensional one-hot vector dynamically according to `{green: 0, blue: 1, orange: 2}`. For this mapping, green is `[1, 0, 0]`, blue is `[0, 1, 0]`, and orange is `[0, 0, 1]`.

The adjacency matrix is dense, unordered, and not normalized in the from-scratch notebooks. This is sufficient for demonstrating message passing, but a production GNN typically uses edge lists or sparse tensors and applies degree normalization.

TYPES OF RAG: ![alt text](image/image.png)

## Why graph convolutions are different

Images and text have a fixed, regularly indexed structure. Graphs have variable node counts and no canonical node ordering. A graph neural network therefore computes node updates from local connectivity rather than absolute coordinates.

For node $i$, a message-passing layer:

1. Transform neighbor and/or root node features.
2. Aggregate messages along incident edges.
3. Combine the aggregate with the node's own representation.
4. Apply a nonlinear activation.

A graph convolution should also be invariant to node permutation: relabeling the nodes must not alter the learned graph-level result.

Core graph-convolution equation:

$$H^{(l+1)} = \sigma\left( \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)} \right)$$

- $\tilde{A}$ is the adjacency matrix, usually including self-loops.
- $\tilde{D}$ is the degree matrix derived from $\tilde{A}$.
- $H^{(l)}$ contains hidden node representations.
- $W^{(l)}$ is the learnable feature transformation.
- $\sigma$ is a nonlinear activation such as ReLU.

The repository's introductory diagrams are preserved below.

![alt text](image/image-1.png)

## From-scratch graph convolution

[`impl_graph_conv.ipynb`](impl_graph_conv.ipynb) and [`node_network_pytorch.ipynb`](node_network_pytorch.ipynb) implement `BasicGraphConvolutionLayer`.

$$Y = AXW_2 + XW_1 + b$$

where:

- $XW_2$ transforms incoming node features into messages.
- $AXW_2$ propagates messages across edges.
- $XW_1$ produces the root-node update.
- $b$ is a learnable output bias.

The implementation uses randomly initialized `nn.Parameter` matrices:

```python
potential_msgs = torch.mm(X, self.w2)
propagated_msgs = torch.mm(adj_matrix, potential_msgs)
root_update = torch.mm(X, self.w1)
output = propagated_msgs + root_update + self.bias
```

The node network stacks two convolution layers, applies ReLU activations, performs global sum pooling, and produces two logits followed by softmax:

```text
X [N, input_features]
        |
        v
Graph convolution -> ReLU
        |
        v
Graph convolution -> ReLU
        |
        v
Global sum pooling -> [graph_count, 32]
        |
        v
Linear 32 -> 16 -> 2
        |
        v
Softmax graph probabilities
```

This implementation is an educational dense-adjacency example rather than a sparse, optimized production GNN.

### Implementation visuals

![alt text](image/image-2.png)

Neural Message Passing for Quantum Chemistry by Justin Gilmer and colleagues, 2017: https://arxiv.org/abs/1704.01212

![alt text](image/image-3.png)!

![alt text](image/image-4.png)

## Manual graph batching

Graph batches are variable-sized: molecules or other graph instances do not share a common node count. The tutorial combines nodes and adjacency matrices into a larger block structure instead of padding graphs.

For graph $i$ with $N_i$ nodes, the batch matrix is constructed as:

$$
X_B=
\begin{bmatrix}
X_1\\
X_2\\
\vdots\\
X_K
\end{bmatrix},
\qquad
A_B=
\mathrm{blockdiag}(A_1,A_2,\ldots,A_K)
$$

The block-diagonal adjacency prevents message passing across graph boundaries.

The node-ownership matrix $B$ has one row per graph and one column per concatenated node:

$$
B_{ig}=1
\quad\text{if node }g\text{ belongs to graph }i
$$

Global sum pooling is then:

$$
Z=BX_B
$$

where row $i$ is the sum of all node embeddings belonging to graph $i$.

```python
def global_sum_pool(X, batch_mat):
    if batch_mat is None or batch_mat.dim() == 1:
        return torch.sum(X, dim=0).unsqueeze(0)
    return torch.mm(batch_mat, X)
```

For one graph, the same operation returns a single graph embedding. For a batch, it returns one fixed-size embedding per graph. The notebook verifies that an isolated graph and the corresponding graph inside a batch produce the same prediction:

```python
torch.all(torch.isclose(G1_single, G1_batch))
```

![alt text](image/image-5.png)

## QM9 molecular property regression

[`pytorch_geometric_gnn.ipynb`](pytorch_geometric_gnn.ipynb) replaces the small synthetic graph with the PyG `QM9` dataset and an edge-aware neural network.

### Dataset representation

PyG represents each molecule as a `Data` object containing:

| Field | Representation |
|---|---|
| `x` | Node features; the QM9 atoms use 11 features per node |
| `edge_index` | Sparse directed edge index derived from molecular bonds |
| `edge_attr` | Bond features; the notebook uses 4 features per edge |
| `y` | Multiple quantum/chemical target columns |
| `batch` | Graph ownership vector generated by PyG `DataLoader` |
| `pos` | 3D coordinates, loaded with the dataset but not consumed by this model |

The QM9 dataset is available at http://quantum-machine.org/datasets/

### Edge-aware model: `NNConv`

The notebook defines a two-layer `NNConv` network:

```text
QM9 DataBatch
      |
      v
NNConv(11 -> 32, edge-conditioned)
      |
      v
ReLU
      |
      v
NNConv(32 -> 16, edge-conditioned)
      |
      v
ReLU
      |
      v
global_add_pool
      |
      v
Linear 16 -> 32 -> ReLU
      |
      v
Linear 32 -> 1
```

An edge-conditioned network is used instead of a fixed edge weight matrix:

```python
conv1_net = nn.Sequential(
    nn.Linear(num_edge_featurs, 32),
    nn.ReLU(),
    nn.Linear(32, num_node_features * 32)
)
```

For edge $ji$, `NNConv` generates a weight matrix $W_\theta(e_{ji})$ from the bond attributes. Its message computation is represented as:

$$
m_{ji}
=
W_\theta(e_{ji})h_j
$$

Node $i$ is updated by an edge sum plus a root transformation:

$$
h_i'
=
Wh_i
+
\sum_{j\in\mathcal N(i)}
W_\theta(e_{ji})h_j
$$

Unlike the basic adjacency-matrix layer, `NNConv` allows bond type to change how neighbor features are transformed.

### Training workflow

The notebook performs the following sequence:

1. Install pinned PyG dependencies and then upgrade PyG.
2. Load `QM9('.')`, allowing PyG to download and cache the dataset in the working directory.
3. Select a target column with `target_idx = 1`.
4. Randomly split the dataset into training, validation, and test partitions.
5. Batch with `DataLoader(..., batch_size=32, shuffle=True)`.
6. Move each batch to CUDA when available.
7. Train with Adam (`lr=0.01`) for four epochs.
8. Minimize mean squared error against the selected target.
9. Compute training and validation loss as loss per graph.
10. Collect test predictions and labels and scatter-plot them.

The training objective is:

$$\mathcal{L} = \frac{1}{N} \sum_{g=1}^{N} \left( \hat{y}_g - y_g \right)^2$$

The notebook does not define a held-out test metric or target normalization. It reports epoch-level average training and validation loss and plots predictions for the selected target.

PyG also provides the molecular graph implementation directly; the relevant NNConv API documentation is: https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/nn/conv/nn_conv.html#NNConv

## Architecture comparison

| Property | From-scratch network | QM9 `NNConv` network |
|---|---|---|
| Graph storage | Dense NumPy/PyTorch adjacency matrices | PyG sparse `edge_index` |
| Node features | 3 one-hot color values | 11 QM9 atom features |
| Edge features | Not used | 4 QM9 bond features |
| Convolution | $AXW_2+XW_1+b$ | Edge-conditioned neural message matrix |
| Batch pooling | Manual ownership matrix | PyG `global_add_pool` |
| Activation | ReLU plus softmax output | ReLU hidden activations |
| Task | Synthetic 2-class graph classification | Molecular property regression |
| Loss | Defined for demonstration but no completed training loop | MSE loss |

## Graph batching invariant

For the manual implementation, a combined adjacency matrix is block-diagonal:

$$
A_B =
\begin{bmatrix}
A_1 & 0 & \cdots & 0\\
0 & A_2 & \cdots & 0\\
\vdots & \vdots & \ddots & \vdots\\
0 & 0 & \cdots & A_K
\end{bmatrix}
$$

The zero blocks prevent information transfer between graphs. The ownership matrix $B$ then separates their pooled embeddings.

Sum pooling is permutation invariant: changing the order of nodes changes $X_B$ and $A_B$, but not the sum of a graph's node embeddings. It is also size-independent because the result remains $K\times d$ for $K$ graphs and fixed embedding width $d$, regardless of graph node counts.

## Technologies

- **Python 3**: notebook runtime.
- **PyTorch**: tensors, learnable parameters, MLP edge networks, optimizers, and backpropagation.
- **PyTorch Geometric**: QM9 dataset loading, `NNConv`, sparse graph batches, and graph pooling.
- **NetworkX**: small tutorial graph construction, adjacency extraction, node attributes, and visualization.
- **NumPy**: matrix and data conversion.
- **Matplotlib**: test prediction-versus-label visualization.
- **Jupyter Notebook**: executable documentation.

## Scope and limitations

- The dense tutorial networks are educational demonstrations, not optimized production implementations.
- The basic convolution does not include degree normalization or self-loop handling.
- The synthetic classifier contains a softmax output but the repository does not provide a complete synthetic training loop.
- The QM9 model uses atom and bond features but ignores `pos`, so it does not model exact 3D geometry or directional properties.
- Training is implemented in the notebook only; there is no reusable library API or command-line entry point.
- The test split is used for prediction collection, while no explicit test metric is reported.
- Target normalization and feature standardization are not performed in the PyG notebook.
- MSE and Adam settings are fixed in code and were not benchmarked or tuned across the repository.

## Advanced topics referenced in this repository

- Spectral graph convolutions and Chebyshev approximations: https://arxiv.org/abs/1606.09375
- Graph Convolutional Networks: https://arxiv.org/abs/1609.02907
- Graph Attention Networks: https://arxiv.org/abs/1710.10903
- DiffPool: https://arxiv.org/abs/1811.01287
- Graph transformers: https://arxiv.org/abs/1911.06455
- Heterogeneous graph transformers: https://arxiv.org/abs/2003.01332
- Variational graph autoencoders: https://arxiv.org/abs/1611.07308
- Constrained graph VAEs: https://arxiv.org/abs/1805.09076
- GraphVAE: https://arxiv.org/abs/1802.03480
- Junction tree VAE for molecule generation: https://arxiv.org/abs/1802.04364
- Molecular graph generation with GNN policy networks: https://arxiv.org/abs/1806.02473
- Graph-based 3D object detection: https://arxiv.org/abs/2003.01251

## Preserved diagram

![alt text](image.png)

## Preserved video references

- https://www.youtube.com/watch?v=GXhBEj1ZtE8
- https://www.youtube.com/watch?v=1DmNdMUbDkg

## Further references

- PyTorch Geometric QM9 API: https://pytorch-geometric.readthedocs.io/
- TorchDrug: https://torchdrug.ai/
- Understanding the representation power of graph neural networks: https://arxiv.org/abs/1907.05008
- Neural message passing for quantum chemistry: https://arxiv.org/abs/1704.01212
- Recommender systems with graph neural networks: https://arxiv.org/abs/1704.06803
- Traffic forecasting with graph neural networks: https://arxiv.org/abs/1707.01926
- Graph convolutional policy network for molecule generation: https://arxiv.org/abs/1806.02473
- Spectral convolutions: https://arxiv.org/abs/1312.6203
- Relational graph attention networks: https://arxiv.org/abs/1904.05811
- GraphNorm: https://arxiv.org/abs/2009.03294
- DeeperGCN / MsgNorm: https://arxiv.org/abs/2006.07739
- Graph molecule generation with reinforcement learning: https://arxiv.org/abs/1810.08678
- GAPNet: https://arxiv.org/abs/1905.08705
