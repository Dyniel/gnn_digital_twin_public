import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from typing import Optional, Tuple, Union

from torch import Tensor
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import softmax
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
    CheckpointImpl,
)

checkpoint_wrapper_fn = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)


class GAT_HE_Conv(GATv2Conv):
    """
    Rozszerzona warstwa GATv2 z:
      - projekcją cech krawędzi (edge_attr) do przestrzeni heads*out_channels,
      - możliwością dodania biasu uwagi (attn_bias) per-węzeł, aby wzmacniać HE.

    Uwaga: trzymamy się prostego przepływu — bez zwracania wag uwagi.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        concat: bool = True,
        dropout: float = 0.0,
        edge_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            concat=concat,
            dropout=dropout,
            edge_dim=None,
            **kwargs,
        )

        self._edge_in_dim = int(edge_dim) if edge_dim is not None else 0
        if self._edge_in_dim > 0:
            self.lin_edge = nn.Linear(self._edge_in_dim, heads * out_channels, bias=False)
        else:
            self.lin_edge = None

        self._edge_proj = None
        self._attn_bias_tensor = None




class GAT_HE(nn.Module):
    """
    Główny model GAT zoptymalizowany pod HE:
      - warstwy GAT_HE_Conv z biasem uwagi,
      - LayerNorm + residual + GELU,
      - dropout,
      - prosty head predykcyjny.

    Konstruktor dopuszcza zarówno jawne parametry, jak i obiekt `consts` (kompatybilność wsteczna).
    """

    def __init__(
        self,
        node_in: int,
        edge_in: int,
        hidden: int,
        out: int,
        heads: int = 4,
        layers: int = 6,
        dropout: float = 0.1,
        attn_bias_beta: float = 0.0,
        use_checkpoint: bool = True,
        consts: Optional[object] = None,
        **kwargs,
    ):
        super().__init__()

        if consts is not None:
            heads = getattr(consts, "GAT_HEADS", heads)
            layers = getattr(consts, "GAT_LAYERS", layers)
            dropout = getattr(consts, "DROPOUT", dropout)
            attn_bias_beta = getattr(consts, "ATTN_BIAS_BETA", attn_bias_beta)

        assert layers >= 2, "GAT_HE wymaga co najmniej 2 warstw (wejściowa + wyjściowa)."

        self.heads = heads
        self.hidden = hidden
        self.out = out
        self.dropout = float(dropout)
        self.attn_bias_beta = float(attn_bias_beta)

        self.gnn = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.projs = nn.ModuleList()

        wrap = (lambda m: checkpoint_wrapper_fn(m)) if use_checkpoint else (lambda m: m)

        input_gat = GAT_HE_Conv(
            in_channels=node_in,
            out_channels=hidden,
            heads=heads,
            concat=True,
            dropout=self.dropout,
            edge_dim=edge_in if edge_in is not None else 0,
        )
        self.gnn.append(wrap(input_gat))
        self.norms.append(nn.LayerNorm(node_in))
        self.projs.append(nn.Linear(node_in, hidden * heads))

        for _ in range(layers - 2):
            mid_gat = GAT_HE_Conv(
                in_channels=hidden * heads,
                out_channels=hidden,
                heads=heads,
                concat=True,
                dropout=self.dropout,
                edge_dim=edge_in if edge_in is not None else 0,
            )
            self.gnn.append(wrap(mid_gat))
            self.norms.append(nn.LayerNorm(hidden * heads))
            self.projs.append(nn.Linear(hidden * heads, hidden * heads))

        out_gat = GAT_HE_Conv(
            in_channels=hidden * heads,
            out_channels=out,
            heads=1,
            concat=False,
            dropout=self.dropout,
            edge_dim=edge_in if edge_in is not None else 0,
        )
        self.gnn.append(out_gat)
        self.norms.append(nn.LayerNorm(hidden * heads))
