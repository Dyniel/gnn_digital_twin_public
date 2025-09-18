# FlowGAT-Velocity: Graph-based Velocity Field Prediction

This repository contains a deep learning model for predicting 3D velocity fields in fluid dynamics simulations. The model, named `FlowGAT-Velocity`, is based on a Graph Attention Network (GAT) and is designed to process unstructured mesh data from CFD simulations.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Dataset](#dataset)
  - [Data Format](#data-format)
  - [Preparation Script](#preparation-script)
- [Configuration](#configuration)
- [Training](#training)
- [Inference](#inference)
- [Model Architecture](#model-architecture)
- [Code Structure](#code-structure)

## Features

-   **Graph Attention Network (GAT)**: Utilizes a GAT-based architecture (`GAT_HE`) to process unstructured graph data.
-   **Physics-informed Loss**: Optionally includes a divergence-based loss term to enforce physical constraints.
-   **Customizable**: Easily configurable through YAML files.
-   **Distributed Training**: Supports multi-GPU training with DDP and FSDP.
-   **VTK/VTU Support**: Includes scripts to process standard VTK/VTU files from CFD simulations.

## Installation

This project uses Python 3. The dependencies are not explicitly listed in a `requirements.txt` or `pyproject.toml` file, but can be inferred from the source code. You will need to install the following packages, preferably in a virtual environment:

```bash
pip install torch torch_geometric numpy pyyaml meshio tqdm wandb
```

**Note on PyTorch Geometric:** Please follow the official installation instructions for `torch_geometric` to ensure that the CUDA-accelerated versions are installed correctly if you plan to use a GPU.

## Dataset

### Data Format

The model expects data to be in `.npz` format, with each file representing a graph. The `GraphNpzDataset` class loads these files. Each `.npz` file should contain the following arrays:

-   `x`: Node features, typically the input velocity vectors. Shape: `[N, F]`, where `N` is the number of nodes and `F` is the number of features.
-   `y`: Target node features, the ground truth velocity vectors. Shape: `[N, 3]`.
-   `edge_index`: The graph connectivity in COO format. Shape: `[2, E]`, where `E` is the number of edges.
-   `pos`: Node positions. Shape: `[N, 3]`.
-   `edge_attr`: Edge features. Shape: `[E, F_e]`. The data preparation script generates 4 edge features: `[dx, dy, dz, distance]`.
-   `u_char`: A characteristic velocity (scalar) for the sample.

The dataset can also handle optional wall-related and positional features, which can be automatically generated or included in the `.npz` files.

### Preparation Script

The script `scripts/prepare_npz_from_vtk.py` is provided to convert VTK/VTU files to the required `.npz` format.

**Usage:**

```bash
python scripts/prepare_npz_from_vtk.py \
    --in-dir /path/to/your/vtk/files \
    --out-dir /path/to/output/npz/files \
    --k 16 \
    --recursive
```

**Arguments:**

-   `--in-dir`: Directory containing the input VTK/VTU files.
-   `--out-dir`: Directory where the output `.npz` files will be saved.
-   `--k`: The number of neighbors for the k-NN graph construction.
-   `--max-nodes`: (Optional) Downsample the mesh to a maximum number of nodes.
-   `--recursive`: (Optional) Scan the input directory recursively.
-   `--data-source`: (Optional) Choose the input velocity field (`noisy`, `clean`, `auto`).

## Configuration

The model and training process are configured using YAML files located in the `config/` directory. The `default.yaml` file contains all available options. You can create a custom configuration file and override the defaults.

Key configuration sections:

-   `data`: Paths to training and validation data, batch size, etc.
-   `model`: Model hyperparameters like hidden dimensions, number of layers, heads, and dropout.
-   `training`: Training parameters like epochs, learning rate, and AMP settings.
-   `scheduler`: Learning rate scheduler parameters.
-   `loss`: Loss function parameters.
-   `weights`: Parameters for the velocity-based weighting in the loss function.
-   `logging`: `wandb` project and run name, output directory, etc.
-   `physics`: Parameters for the physics-informed loss components.

## Training

To start the training process, run the `train.py` script with your configuration file:

```bash
python src/flowgat_velocity/train.py --config config/train_velocity.yaml
```

-   The script will load the data, build the model, and start training according to the specified configuration.
-   Checkpoints are saved to the `outputs/` directory (or as configured in `logging.output_dir`).
-   If `logging.use_wandb` is true, metrics will be logged to Weights & Biases.

For multi-GPU training, you can use `torchrun`:

```bash
torchrun --nproc_per_node=NUM_GPUS src/flowgat_velocity/train.py --config config/train_velocity.yaml
```

## Inference

To run inference on new data with a trained model, use the `infer.py` script:

```bash
python src/flowgat_velocity/infer.py \
    --weights /path/to/your/model_weights.pt \
    --data /path/to/your/npz/data \
    --out /path/to/output/vtu/results
```

-   `--weights`: Path to the saved model state dictionary (`.pt` file).
-   `--data`: Path to a single `.npz` file or a directory containing `.npz` files.
-   `--out`: Directory to save the output VTU files, which will contain the predicted velocity fields for visualization.

## Model Architecture

The core of the project is the `GAT_HE` model, a deep Graph Attention Network designed for predicting velocity fields in unstructured meshes. The "HE" in the name likely stands for "High Energy," reflecting its focus on accurately predicting high-velocity regions in the flow.

The architecture is built as a sequence of custom GAT blocks, employing pre-normalization and residual connections for stable and effective training of a deep graph network.

### High-Level View

The overall data flow through the `GAT_HE` model can be summarized as follows:

```mermaid
graph TD
    A[Input Data: x, edge_index, edge_attr, weights] --> B[Input GAT Block]
    B --> C{... N-2 Middle GAT_HE Blocks ...}
    C --> D[Output GAT Layer]
    D --> E[Predicted Velocity]

    style A fill:#f9f,stroke:#333,stroke-width:2px
    style E fill:#bbf,stroke:#333,stroke-width:2px
```

The model consists of:
1.  An **Input GAT Block** that takes the initial node features and projects them into the hidden space.
2.  A series of **Middle GAT_HE Blocks** that iteratively update the node representations.
3.  A final **Output GAT Layer** that transforms the node representations into the final 3D velocity predictions.

### GAT_HE Block

Each of the middle blocks in the network follows the "pre-norm" pattern, which is known to improve the training of deep GNNs. The structure of a single `GAT_HE` block is as follows:

```mermaid
graph TD
    subgraph GAT_HE Block
        direction TB
        Input(x) --> Norm(LayerNorm)
        Input --> Proj(Residual Projection)

        Norm --> GAT_Conv(GAT_HE_Conv)

        GAT_Conv --> Add(+)
        Proj --> Add(+)

        Add --> GELU
        GELU --> Dropout_Layer(Dropout)
        Dropout_Layer --> Output(x')
    end
```

The operations within a block are:
1.  **Residual Connection**: A linear projection is applied to the input features `x` to match the output dimension of the GAT layer. This forms the skip connection.
2.  **Pre-Normalization**: The input features `x` are normalized using `LayerNorm` *before* the GAT convolution.
3.  **GAT Convolution**: The core computation is performed by the `GAT_HE_Conv` layer.
4.  **Addition**: The output of the GAT layer is added to the result of the residual projection.
5.  **Activation**: A `GELU` activation function is applied.
6.  **Dropout**: A standard dropout layer is applied for regularization.

The final output layer is simpler: it consists of just a `LayerNorm` followed by the `GAT_HE_Conv` layer, without the residual connection, activation, or dropout.

### The `GAT_HE_Conv` Layer

The `GAT_HE_Conv` layer is a custom convolution layer that extends `torch_geometric.nn.GATv2Conv`. It introduces two key enhancements:

1.  **Edge Feature Integration**: While standard GAT layers operate on node features, `GAT_HE_Conv` can also incorporate edge features. It does this by applying a linear projection to the `edge_attr` tensor and adding the result to the attention logits. This allows the model to learn from the geometric properties of the graph, such as the distance and direction between nodes.

2.  **Attention Biasing**: The layer can accept an `attn_bias` tensor. This is a per-node bias that is added to the attention logits before the softmax normalization. This mechanism is used to dynamically increase the attention paid to certain nodes during training. In this project, the attention bias is calculated from a `weights` tensor `w`, which is typically based on the velocity magnitude (`attn_bias = beta * (w - 1.0)`). This encourages the model to focus more on high-velocity regions, which are often the most challenging to predict accurately.

These architectural choices make the `GAT_HE` model a powerful and flexible tool for graph-based regression tasks, particularly in the domain of physics simulations.

## Code Structure

```
.
├── config/                 # YAML configuration files
│   ├── default.yaml
│   └── ...
├── scripts/                # Data preparation scripts
│   └── prepare_npz_from_vtk.py
└── src/
    └── flowgat_velocity/
        ├── dataset.py      # GraphNpzDataset class
        ├── model.py        # GAT_HE model architecture
        ├── train.py        # Main training script
        ├── infer.py        # Inference script
        ├── metrics.py      # Custom metrics
        ├── weights.py      # Loss weighting functions
        └── utils/
            ├── vtk_io.py   # VTK/VTU utility functions
            └── ...
```
