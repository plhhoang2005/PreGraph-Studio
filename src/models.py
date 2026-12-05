"""Four directed GNN encoders with Skip Connection and Asymmetric Edge Decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, SAGEConv


class PrerequisiteGNN(nn.Module):
    """Unified GNN encoder + asymmetric directed edge decoder for prerequisite prediction."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 64,
        encoder_type: str = "GATv2",
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.encoder_type = encoder_type
        self.dropout = dropout

        if encoder_type == "GCN":
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, out_dim)
        elif encoder_type == "GraphSAGE":
            self.conv1 = SAGEConv(in_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, out_dim)
        elif encoder_type == "GAT":
            heads = 4
            assert hidden_dim % heads == 0
            self.conv1 = GATConv(in_dim, hidden_dim // heads, heads=heads, concat=True, dropout=0.2)
            self.conv2 = GATConv(hidden_dim, out_dim, heads=heads, concat=False, dropout=0.2)
        elif encoder_type == "GATv2":
            heads = 4
            assert hidden_dim % heads == 0
            self.conv1 = GATv2Conv(in_dim, hidden_dim // heads, heads=heads, concat=True, dropout=0.2)
            self.conv2 = GATv2Conv(hidden_dim, out_dim, heads=heads, concat=False, dropout=0.2)
        else:
            raise ValueError(
                f"Unsupported encoder_type='{encoder_type}'. Expected GCN, GAT, GATv2, or GraphSAGE."
            )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        # Skip projection preserves raw LLM semantics for isolated / cold-start nodes.
        self.skip_proj = nn.Linear(in_dim, out_dim)

        # Asymmetric directed edge decoder: [z_A, z_B, z_A - z_B, z_A * z_B]
        self.decoder = nn.Sequential(
            nn.Linear(4 * out_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute node representations z via 2-layer GNN + Skip Connection."""
        h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        return h + self.skip_proj(x)

    def decode(self, z: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        """Compute directed edge logits for pairs of shape [2, E]."""
        z_src = z[edge_pairs[0]]
        z_dst = z[edge_pairs[1]]
        edge_feat = torch.cat([z_src, z_dst, z_src - z_dst, z_src * z_dst], dim=-1)
        return self.decoder(edge_feat).squeeze(-1)

    def predict_proba(self, z: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        """Compute directed edge probabilities P(src -> dst) in [0, 1]."""
        return torch.sigmoid(self.decode(z, edge_pairs))
