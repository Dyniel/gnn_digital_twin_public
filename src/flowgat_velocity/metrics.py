import torch

@torch.no_grad()
def ewrmse_he(pred, target, he_mask, u_char=1.0, power=2.0, w_max=50.0, eps=1e-8):
    """Weighted RMSE computed only over HE mask (boolean).
    pred, target: (N,3); he_mask: (N,) bool"""
    if pred.numel() == 0:
        return torch.tensor(0.0, device=pred.device)

    speed = torch.linalg.norm(target, dim=-1)  # (N,)
    if he_mask is None:
        he_mask = torch.ones_like(speed, dtype=torch.bool)

    w = (speed / max(float(u_char), 1e-8)).pow(float(power))
    w = torch.clamp(w, min=1.0, max=float(w_max))

    se = torch.sum((pred - target)**2, dim=-1)
    w_sel = w[he_mask]
    se_sel = se[he_mask]
    if w_sel.numel() == 0:
        return torch.tensor(0.0, device=pred.device)

    mse = (w_sel * se_sel).sum() / (w_sel.sum() + eps)
    return torch.sqrt(mse + eps)

@torch.no_grad()
def pp_at_rel(pred, target, he_mask, rel_thr=0.10, eps=1e-8):
    """Precision@relative-error threshold on HE mask."""
    if pred.numel() == 0:
        return torch.tensor(0.0, device=pred.device)
    speed = torch.linalg.norm(target, dim=-1)
    if he_mask is None:
        he_mask = torch.ones_like(speed, dtype=torch.bool)

    rel = torch.linalg.norm(pred - target, dim=-1) / (speed + eps)
    rel = rel[he_mask]
    if rel.numel() == 0:
        return torch.tensor(0.0, device=pred.device)
    return (rel <= float(rel_thr)).float().mean()

METRICS = {
    "ewrmse_he": ewrmse_he,
    "pp_at_rel": pp_at_rel,
}

try:
    from torch_scatter import scatter_add
except ImportError:
    def scatter_add(*args, **kwargs):
        raise NotImplementedError("torch_scatter is not available, which is required for divergence calculation.")

@torch.no_grad()
def graph_divergence(pos, edge_index, u, use_inv_r_weight=True, eps=1e-9):
    """
    Computes graph-based divergence on a set of points.
    Inputs:
        pos (Tensor [N, 3]): Node positions.
        edge_index (Tensor [2, E]): Edge indices.
        u (Tensor [N, 3]): Velocity field at nodes.
        use_inv_r_weight (bool): If True, use 1/r weighting. Otherwise, use uniform weights.
        eps (float): Small epsilon for numerical stability.
    Returns:
        div (Tensor [N]): Divergence at each node.
    """
    row, col = edge_index
    d = pos[col] - pos[row]
    d_norm_sq = (d * d).sum(dim=-1)

    du = u[col] - u[row]

    phi_ij = (du * d).sum(dim=-1) / (d_norm_sq + eps)

    if use_inv_r_weight:
        w_ij = 1.0 / (torch.sqrt(d_norm_sq) + eps)
    else:
        w_ij = torch.ones_like(phi_ij)

    num_i = scatter_add(w_ij * phi_ij, row, dim=0, dim_size=pos.size(0))
    den_i = scatter_add(w_ij, row, dim=0, dim_size=pos.size(0))

    div = num_i / (den_i + eps)
    return div

@torch.no_grad()
def median_kdist_from_edge_index(pos, edge_index, batch=None, k=None):
    """
    Computes the median distance to the k-th neighbor for each node in a batch.
    If k is None, it computes the median edge length as a robust proxy.
    """
    row, col = edge_index
    dists = torch.linalg.norm(pos[col] - pos[row], dim=-1)
    # For simplicity and robustness, we use the median of all edge lengths.
    # A true k-NN distance would require building a separate k-NN graph.
    return torch.median(dists)

@torch.no_grad()
def compute_divergence_metrics(
    pred, y, pos, edge_index, batch,
    U_char, he_mask,
    cfg_phys,
):
    """
    Computes a set of divergence-related metrics.
    """
    results = {}
    eps = 1e-9

    # 1. Compute divergence on prediction
    div_pred = graph_divergence(pos, edge_index, pred, use_inv_r_weight=cfg_phys.get('use_inv_r_weight', True))

    # 2. Non-dimensionalization
    L_char = median_kdist_from_edge_index(pos, edge_index, batch, k=cfg_phys.get('k_div'))
    div_pred_nd = (L_char / (U_char + eps)) * div_pred

    results['raw_div_pred'] = div_pred
    results['raw_div_pred_nd'] = div_pred_nd

    # 3. Compute metrics on non-dimensional divergence
    abs_div_nd = torch.abs(div_pred_nd)
    results['phys/div_mae_nd'] = torch.mean(abs_div_nd).item()
    results['phys/div_rmse_nd'] = torch.sqrt(torch.mean(div_pred_nd**2)).item()
    results['phys/div_p95_nd'] = torch.quantile(abs_div_nd, 0.95).item()
    results['phys/div_max_nd'] = torch.max(abs_div_nd).item()

    tau_abs_nd = cfg_phys.get('tau_abs_nd', 1e-3)
    results[f'phys/pp_div_le_{tau_abs_nd:.0e}_abs'] = torch.mean((abs_div_nd <= tau_abs_nd).float()).item()

    # 4. Metrics in High-Energy region
    if he_mask is not None and he_mask.sum() > 0:
        abs_div_nd_he = abs_div_nd[he_mask]
        div_nd_he = div_pred_nd[he_mask]
        if div_nd_he.numel() > 0:
            results['phys/div_mae_nd_he'] = torch.mean(abs_div_nd_he).item()
            results['phys/div_rmse_nd_he'] = torch.sqrt(torch.mean(div_nd_he**2)).item()
            results['phys/div_p95_nd_he'] = torch.quantile(abs_div_nd_he, 0.95).item()
            results['phys/div_max_nd_he'] = torch.max(abs_div_nd_he).item()

    # 5. Baseline on ground truth (optional)
    if cfg_phys.get('use_baseline_true', False) and y is not None:
        div_true = graph_divergence(pos, edge_index, y, use_inv_r_weight=cfg_phys.get('use_inv_r_weight', True))
        div_true_nd = (L_char / (U_char + eps)) * div_true

        results['raw_div_true'] = div_true
        results['raw_div_true_nd'] = div_true_nd

        abs_div_true_nd = torch.abs(div_true_nd)
        results['phys/div_true_rmse_nd'] = torch.sqrt(torch.mean(div_true_nd**2)).item()
        results['phys/div_true_p95_nd'] = torch.quantile(abs_div_true_nd, 0.95).item()

        tau_data_nd = max(tau_abs_nd, torch.quantile(abs_div_true_nd, 0.95).item())
        results['phys/pp_div_le_tau_data'] = torch.mean((abs_div_nd <= tau_data_nd).float()).item()
        results['phys/tau_data_nd'] = tau_data_nd

    # Histogram data for logging
    if cfg_phys.get('log_histogram', False):
        results['hist_abs_div_nd'] = torch.abs(div_pred_nd)

    return results
