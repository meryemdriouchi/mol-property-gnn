"""GINE: the GIN variant that also uses bond (edge) features.

Same update as GIN, but the message from neighbour j to node i adds the bond
embedding:  m_ij = ReLU(x_j + EdgeMLP(edge_attr_ij)). This matches the
GIN-with-edge-features variant used by Hu et al. (ICLR 2020). Plain GIN
ignores bond types; GINE can distinguish single from double bonds, which
often matters for chemistry.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing

from .gin import GIN, graph_readout

Aggr = Literal["add", "mean", "max"]


class GINELayer(MessagePassing):
    """GIN update with edge features folded into the message."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        bond_dim: int,
        mlp_layers: int = 2,
        eps: float = 0.0,
        train_eps: bool = False,
        aggr: Aggr = "add",
    ) -> None:
        super().__init__(aggr=aggr)
        from .gin import make_mlp

        self.mlp = make_mlp(in_dim, hidden_dim, mlp_layers, out_dim=hidden_dim)
        # Project the one-hot bond features into the hidden space per layer.
        self.bond_encoder = nn.Sequential(nn.Linear(bond_dim, hidden_dim), nn.ReLU())
        if train_eps:
            self.eps = nn.Parameter(torch.tensor(float(eps)))
        else:
            self.register_buffer("eps", torch.tensor(float(eps)))

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return torch.relu(x_j + self.bond_encoder(edge_attr))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return self.mlp((1 + self.eps) * x + agg)


class GINE(nn.Module):
    """GIN-encoder variant with bond features; same readout/head as GIN."""

    def __init__(
        self,
        in_dim: int,
        bond_dim: int,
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
        self.dropout = nn.Dropout(dropout)
        self.readout_aggr = readout_aggr
        self.embedding = nn.Linear(in_dim, hidden_dim)  # project one-hot input to hidden
        self.layers = nn.ModuleList(
            GINELayer(
                hidden_dim,
                hidden_dim,
                bond_dim=bond_dim,
                mlp_layers=mlp_layers,
                train_eps=train_eps,
                aggr=aggr,
            )
            for layer in range(num_layers)
        )
        head_in = (num_layers + 1) * hidden_dim
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tasks),
        )

    def encode_nodes(self, data: Data) -> list[torch.Tensor]:
        """Node embeddings at every depth, [x_emb, h_1, ..., h_L] (same contract as GIN encoder)."""
        h = self.embedding(data.x)
        embeddings = [h]
        for layer in self.layers:
            h = layer(h, data.edge_index, data.edge_attr)
            if layer is not self.layers[-1]:
                h = self.dropout(torch.relu(h))
            else:
                h = self.dropout(h)
            embeddings.append(h)
        return embeddings

    def forward(self, data: Data) -> torch.Tensor:
        embeddings = self.encode_nodes(data)
        graph_reps = [graph_readout(h, data.batch, self.readout_aggr) for h in embeddings]
        return self.head(torch.cat(graph_reps, dim=-1))
