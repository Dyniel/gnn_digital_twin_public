import os
import numpy as np
import meshio
import torch

def save_points_vtu_extended(
    pos: np.ndarray,
    true_vel: np.ndarray,
    pred_vel: np.ndarray,
    w_node: np.ndarray,
    batch: np.ndarray,
    save_dir: str,
    epoch: int,
    global_idx: int,
    hit_mask: np.ndarray,
    missed_he_mask: np.ndarray,
    div_pred: torch.Tensor = None,
    div_pred_nd: torch.Tensor = None,
    div_true: torch.Tensor = None,
    div_true_nd: torch.Tensor = None,
):
    """
    Saves points from a batch of graphs as individual .vtu files, with extended fields.
    """
    os.makedirs(save_dir, exist_ok=True)

    div_pred_np = div_pred.cpu().numpy() if div_pred is not None else None
    div_pred_nd_np = div_pred_nd.cpu().numpy() if div_pred_nd is not None else None
    div_true_np = div_true.cpu().numpy() if div_true is not None else None
    div_true_nd_np = div_true_nd.cpu().numpy() if div_true_nd is not None else None

    unique_graphs = np.unique(batch)

    for g_idx in unique_graphs:
        mask = (batch == g_idx)

        pts = pos[mask]
        u_t = true_vel[mask]
        u_p = pred_vel[mask]
        w = w_node[mask]
        h_mask = hit_mask[mask]
        m_he_mask = missed_he_mask[mask]

        assert pts.ndim == 2 and pts.shape[1] == 3, "pos must be of shape [N, 3]"
        assert u_t.shape == pts.shape and u_p.shape == pts.shape, "U_true and U_pred must be [N, 3]"
        assert w.ndim == 1, "w_node must be of shape [N]"

        u_err = u_p - u_t
        u_mag_true = np.linalg.norm(u_t, axis=-1)
        u_mag_pred = np.linalg.norm(u_p, axis=-1)
        u_err_mag = np.linalg.norm(u_err, axis=-1)
        u_rel_err = u_err_mag / (u_mag_true + 1e-8)

        point_data = {
            "U_true": u_t,
            "U_pred": u_p,
            "U_err": u_err,
            "U_mag_true": u_mag_true.astype(np.float32),
            "U_mag_pred": u_mag_pred.astype(np.float32),
            "U_rel_err": u_rel_err.astype(np.float32),
            "W_node": w.astype(np.float32),
            "mask_hit": h_mask.astype(np.int32),
            "mask_missed_he": m_he_mask.astype(np.int32),
        }

        if div_pred_np is not None:
            point_data["div_pred"] = div_pred_np[mask].astype(np.float32)
        if div_pred_nd_np is not None:
            point_data["div_pred_nd"] = div_pred_nd_np[mask].astype(np.float32)
        if div_true_np is not None:
            point_data["div_true"] = div_true_np[mask].astype(np.float32)
        if div_true_nd_np is not None:
            point_data["div_true_nd"] = div_true_nd_np[mask].astype(np.float32)

        n = pts.shape[0]
        cells = [("vertex", np.arange(n, dtype=np.int64).reshape(-1, 1))]

        mesh = meshio.Mesh(points=pts, cells=cells, point_data=point_data)

        file_stem = f"sample_{global_idx + g_idx:04d}_e{epoch:03d}"
        out_path = os.path.join(save_dir, f"{file_stem}.vtu")
        mesh.write(out_path)
