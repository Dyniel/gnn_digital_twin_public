import os
import glob
import json
import logging
import numpy as np
import torch
import pyvista as pv
from torch_geometric.nn import knn_graph
from tqdm import tqdm

log = logging.getLogger(__name__)


def _process_vtk_to_graph(path, k, vel_key_in, vel_key_out="U", max_nodes=None, use_log_norm=False, u_char=None):
    """
    Reads a single VTK/VTU file and converts it to a graph data dictionary.
    This is a helper function for generate_npz_files.
    Optionally applies log normalization to the input velocity features.
    """
    try:
        mesh = pv.read(path)
    except Exception as e:
        log.error(f"Error reading {path}: {e}")
        return None

    pos = torch.from_numpy(mesh.points.astype(np.float32))

    if vel_key_in not in mesh.point_data:
        log.warning(f"Input velocity key '{vel_key_in}' not found in {path}. Skipping.")
        return None
    if vel_key_out not in mesh.point_data:
        log.warning(f"Target velocity key '{vel_key_out}' not found in {path}. Skipping.")
        return None

    x_in = torch.from_numpy(mesh.point_data[vel_key_in].astype(np.float32))
    y_out = torch.from_numpy(mesh.point_data[vel_key_out].astype(np.float32))

    if use_log_norm:
        if u_char is None:
            log.warning("`use_log_norm` is True, but `u_char` is not provided. Skipping normalization.")
        else:
            speed = torch.linalg.norm(x_in, dim=1)
            direction = x_in / (speed.unsqueeze(1) + 1e-8)
            log_magnitude = torch.log1p(speed / u_char)
            x_in = log_magnitude.unsqueeze(1) * direction

    num_nodes = pos.shape[0]
    if max_nodes is not None and num_nodes > max_nodes:
        perm = torch.randperm(num_nodes)
        indices = perm[:max_nodes]
        pos, x_in, y_out = pos[indices], x_in[indices], y_out[indices]

    edge_index = knn_graph(pos, k=k, loop=False)
    row, col = edge_index
    diff = pos[col] - pos[row]
    dist = torch.norm(diff, p=2, dim=-1, keepdim=True)
    edge_attr = torch.cat([diff, dist], dim=-1)

    return {
        'pos': pos.numpy(), 'x': x_in.numpy(), 'y': y_out.numpy(),
        'edge_index': edge_index.numpy(), 'edge_attr': edge_attr.numpy()
    }




