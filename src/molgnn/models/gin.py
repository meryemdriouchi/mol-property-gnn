"""Graph Isomorphism Network (GIN) after Xu et al., ICLR 2019.

Design choices follow the paper ("GIN-0" by default):
- Update rule:  h_v = MLP((1 + eps) * h_v + sum_{u in N(v)} h_u)
- eps fixed at 0 (``train_eps=True`` learns it per layer, paper ablation)
- Aggregator switch: "add" (default) | "mean" | "max"
- MLP depth switch: 2 layers (default) | 1 linear layer (paper ablation)
- Batch norm on every hidden layer
- Graph embedding = readout (sum by default) of node features at EVERY depth
  including the input layer, concatenated, then a small head with dropout.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, global_add_pool, global_max_pool, global_mean_pool

Aggr = Literal["add", "mean", "max"]


def make_mlp(in_dim: int, hidden_dim: int, num_layers: int, out_dim: int | None = None) -> nn.Sequential:
    """Build the MLP used inside each GIN layer.

    - num_layers=1 -> single linear map in_dim -> out_dim (paper ablation).
    - num_layers=2 (default) -> Linear(in,hidden) -> BN -> ReLU -> Linear(hidden,out).
    """
    if num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    out_dim = out_dim or hidden_dim
    if num_layers == 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()]
    for _ in range(num_layers - 2):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class GINLayer(MessagePassing):
    """One GIN update layer: MLP((1 + eps) * x + aggregate(neighbors))."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        mlp_layers: int = 2,
        eps: float = 0.0,
        train_eps: bool = False,
        aggr: Aggr = "add",
    ) -> None:
        super().__init__(aggr=aggr)  # PyG aggregation: add == sum, mean, max
        self.mlp = make_mlp(in_dim, hidden_dim, mlp_layers, out_dim=hidden_dim)
        self.train_eps = train_eps
        if train_eps:
            self.eps = nn.Parameter(torch.tensor(float(eps)))
        else:
            self.register_buffer("eps", torch.tensor(float(eps)))

    def message(self, x_j: torch.Tensor) -> torch.Tensor:
        """Message from neighbour j to node i is just j's features (GIN)."""
        return x_j

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        agg = self.propagate(edge_index, x=x)  # sum/mean/max over neighbours
        return self.mlp((1 + self.eps) * x + agg)


def graph_readout(h: torch.Tensor, batch: torch.Tensor, aggr: Aggr = "add") -> torch.Tensor:
    """Pool node features into one graph vector per graph in the batch."""
    pool = {"add": global_add_pool, "mean": global_mean_pool, "max": global_max_pool}
    return pool[aggr](h, batch)


class GINEncoder(nn.Module):
    """Stack of GIN layers producing one node embedding per depth.

    The raw one-hot input is first projected to the hidden size (the paper's
    "AtomEncoder"), so the depth-0 readout has the same width as every other
    layer. ``forward`` returns the list [x_emb, h_1, ..., h_L] for the
    concatenated multi-depth readout (paper Eq. 4.2). The final node
    embedding (``h_L``) is what pretraining consumes.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        mlp_layers: int = 2,
        train_eps: bool = False,
        aggr: Aggr = "add",
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.embedding = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            GINLayer(hidden_dim, hidden_dim, mlp_layers=mlp_layers,
                     train_eps=train_eps, aggr=aggr)
            for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, data: Data) -> list[torch.Tensor]:
        h = self.embedding(data.x)
        embeddings = [h]  # depth 0 = embedded input features
        for layer in self.layers:
            h = layer(h, data.edge_index)
            if layer is not self.layers[-1]:
                h = self.dropout(torch.relu(h))
            else:
                h = self.dropout(h)  # last layer: no ReLU (paper convention)
            embeddings.append(h)
        return embeddings

    def final_node_embedding(self, data: Data) -> torch.Tensor:
        """Per-node output of the last layer (used by the pretraining head)."""
        return self.forward(data)[-1]


class GIN(nn.Module):
    """Full GIN model: encoder + concatenated readout at all depths + head."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 300,
        num_layers: int = 5,
        mlp_layers: int = 2,
        train_eps: bool = False,
        aggr: Aggr = "add",
        readout_aggr: Aggr = "add",
        dropout: float = 0.5,
        num_tasks: int = 1,
    ) -> None:
        super().__init__()
        self.encoder = GINEncoder(
            in_dim, hidden_dim, num_layers, mlp_layers=mlp_layers,
            train_eps=train_eps, aggr=aggr, dropout=dropout,
        )
        self.readout_aggr = readout_aggr
        head_in = (num_layers + 1) * hidden_dim  # one readout per depth incl. input
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tasks),
        )

    def forward(self, data: Data) -> torch.Tensor:
        embeddings = self.encoder(data)
        graph_reps = [graph_readout(h, data.batch, self.readout_aggr) for h in embeddings]
        return self.head(torch.cat(graph_reps, dim=-1))  # logits, shape [B, num_tasks]
