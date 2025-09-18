import torch

def compute_speed(y):
    return torch.linalg.norm(y, dim=-1)

def weights_power(y, u_char: float = 1.0, p: float = 2.0, w_cap: float = 20.0):
    s = compute_speed(y)
    w = 1.0 + torch.pow(s / max(u_char, 1e-6), p)
    if w_cap is not None and w_cap > 0:
        w = torch.clamp(w, max=w_cap)
    return w

def weights_quantile(y, he_quantile: float = 0.9, w_he: float = 10.0):
    s = compute_speed(y)
    q = torch.quantile(s, he_quantile)
    w = torch.ones_like(s)
    w = torch.where(s >= q, torch.full_like(s, w_he), w)
    return w, q
