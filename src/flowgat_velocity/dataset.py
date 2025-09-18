import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.data import Data

_EPS = 1e-8

def _np2t(x, dtype=None):
    if x is None:
        return None
    t = torch.from_numpy(np.asarray(x))
    if dtype is not None:
        t = t.to(dtype)
    return t

def _sanitize_(t: torch.Tensor):
    if t is None:
        return
    mask = ~torch.isfinite(t)
    if mask.any():
        t[mask] = 0.0

def _get_env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")

def _stack_if_keys(z, keys):
    """Return np.array(N,len(keys)) if all keys exist, else None."""
    try:
        arrs = [np.asarray(z[k], dtype=np.float32) for k in keys]
    except KeyError:
        return None
    n = arrs[0].shape[0]
    if any(a.shape[0] != n or a.ndim != 1 for a in arrs):
        return None
    return np.stack(arrs, axis=1)

class GraphNpzDataset(TorchDataset):
    """
    Czyta .npz (pos/x/y/edge_*).

    ZAWSZE dokleja do x dwie cechy od ścian (jeśli brak ścian → zera):
      [ log1p(wall_d / (wall_r0+eps)), wall_near_mask ]

    Dodatkowo, jeśli w pliku są nowe featury pozycyjne:
      - feat_centerline (N,4)  = [s_norm, r/R, cosθ, sinθ]
        * alternatywnie cztery oddzielne klucze:
          [cl_s_norm, cl_r_over_R|cl_r_norm, cl_theta_cos, cl_theta_sin]
      - feat_fourier   (N,2F)  (np. sin/cos harmonik s_norm)
        * jeżeli brak, a dostępne s_norm, można WŁĄCZYĆ auto-komputację
          z s_norm ustawiając:  FLOWGAT_FEAT_FOURIER=1
          (domyślnie K=6 harmonicznych, k=0..K-1, sin(2^k π s), cos(...))
          K zmienisz przez FLOWGAT_FOURIER_K (int).
    """
    def __init__(self, root_dir: str, recursive: bool = True, allow_pickle: bool = False):
        self.root_dir = root_dir
        self.allow_pickle = allow_pickle
        p = Path(root_dir)
        files = p.rglob("*.npz") if recursive else p.glob("*.npz")
        self.files = sorted(str(f) for f in files)
        if not self.files:
            raise RuntimeError(f"No .npz files found under {root_dir}")

        self.use_centerline = _get_env_bool("FLOWGAT_FEAT_CENTERLINE", True)
        self.use_fourier    = _get_env_bool("FLOWGAT_FEAT_FOURIER",   True)
        try:
            self.fourier_k = int(os.environ.get("FLOWGAT_FOURIER_K", "6"))
        except Exception:
            self.fourier_k = 6

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int) -> Data:
        f = self.files[idx]
        with np.load(f, allow_pickle=self.allow_pickle) as z:
            x  = np.asarray(z["x"], dtype=np.float32)
            y  = np.asarray(z["y"], dtype=np.float32)
            ei = np.asarray(z["edge_index"], dtype=np.int64)

            ea  = np.asarray(z["edge_attr"], dtype=np.float32) if "edge_attr" in z else None
            pos = np.asarray(z["pos"], dtype=np.float32) if "pos" in z else None
            u_char = float(z["u_char"]) if "u_char" in z else None

            has_walls = all(k in z for k in ("wall_n","wall_d","wall_r0","wall_near_mask"))
            if has_walls:
                wall_n   = np.asarray(z["wall_n"], dtype=np.float32)
                wall_d   = np.asarray(z["wall_d"], dtype=np.float32)
                wall_r0  = float(z["wall_r0"])
                wall_near= np.asarray(z["wall_near_mask"]).astype(bool)
                wall_idx = np.asarray(z["wall_idx"], dtype=np.int64) if "wall_idx" in z else None
                wall_w   = np.asarray(z["wall_w"], dtype=np.float32) if "wall_w" in z else None
                wall_Un  = np.asarray(z["wall_Un_gt"], dtype=np.float32) if "wall_Un_gt" in z else None
            else:
                wall_n = wall_d = wall_near = wall_idx = wall_w = wall_Un = None
                wall_r0 = None

            add_blocks_np = []
            cl_np = None
            if self.use_centerline:
                if "feat_centerline" in z:
                    cl_np = np.asarray(z["feat_centerline"], dtype=np.float32)
                else:
                    r_key = "cl_r_over_R" if "cl_r_over_R" in z else ("cl_r_norm" if "cl_r_norm" in z else None)
                    if r_key is not None:
                        cl_np = _stack_if_keys(
                            z,
                            ["cl_s_norm", r_key, "cl_theta_cos", "cl_theta_sin"]
                        )
                if cl_np is not None and cl_np.shape[0] == x.shape[0] and cl_np.shape[1] == 4:
                    add_blocks_np.append(cl_np)
                else:
                    cl_np = None

            if self.use_fourier:
                ff_np = None
                if "feat_fourier" in z:
                    ff_np = np.asarray(z["feat_fourier"], dtype=np.float32)
                    if ff_np.ndim != 2 or ff_np.shape[0] != x.shape[0] or ff_np.shape[1] <= 0:
                        ff_np = None
                else:
                    s_norm = None
                    if cl_np is not None:
                        s_norm = cl_np[:, 0]
                    elif "cl_s_norm" in z:
                        s_norm = np.asarray(z["cl_s_norm"], dtype=np.float32)
                    if s_norm is not None and s_norm.shape[0] == x.shape[0]:
                        K = max(int(self.fourier_k), 0)
                        if K > 0:
                            hs = []
                            for k in range(K):
                                w = (2.0 ** k) * np.pi
                                hs.append(np.sin(w * s_norm))
                                hs.append(np.cos(w * s_norm))
                            ff_np = np.stack(hs, axis=1).astype(np.float32)
                if ff_np is not None:
                    add_blocks_np.append(ff_np)

        N = x.shape[0]
        if y.shape[0] != N:
            raise ValueError(f"[{f}] x and y have different N: {x.shape} vs {y.shape}")
        if pos is not None and pos.shape[0] != N:
            raise ValueError(f"[{f}] pos and x have different N: {pos.shape} vs {x.shape}")
        if ei.shape[0] != 2:
            raise ValueError(f"[{f}] edge_index must be [2,E], got {ei.shape}")
        if has_walls:
            if wall_n.shape[0] != N or wall_d.shape[0] != N or wall_near.shape[0] != N:
                raise ValueError(f"[{f}] wall_* size mismatch with N={N}")
            if wall_idx is not None and wall_idx.shape[0] != N:
                raise ValueError(f"[{f}] wall_idx first dim != N")

        x_t  = _np2t(x,  torch.float32)
        y_t  = _np2t(y,  torch.float32)
        ei_t = _np2t(ei, torch.int64)
        ea_t = _np2t(ea, torch.float32) if ea is not None else None
        pos_t= _np2t(pos,torch.float32) if pos is not None else None

        data = Data(x=x_t, y=y_t, edge_index=ei_t)
        if ea_t is not None:
            data.edge_attr = ea_t
        if pos_t is not None:
            data.pos = pos_t
        data.name = os.path.relpath(f, self.root_dir).replace(".npz", "")
        if u_char is not None:
            data.u_char = torch.tensor(u_char, dtype=torch.float32)

        if has_walls:
            data.wall_n = _np2t(wall_n, torch.float32)
            data.wall_d = _np2t(wall_d, torch.float32)
            data.wall_r0 = torch.tensor(wall_r0, dtype=torch.float32)
            data.wall_near_mask = torch.from_numpy(wall_near)
            if wall_idx is not None:
                data.wall_idx = _np2t(wall_idx, torch.int64)
            if wall_w is not None:
                data.wall_w = _np2t(wall_w, torch.float32)
            data.has_walls = torch.tensor(True)

            d_feat = torch.log1p((data.wall_d / (data.wall_r0 + _EPS)).clamp_min(0.0)).unsqueeze(1)
            is_near = data.wall_near_mask.float().unsqueeze(1)
        else:
            data.has_walls = torch.tensor(False)
            d_feat = torch.zeros((N,1), dtype=torch.float32)
            is_near = torch.zeros((N,1), dtype=torch.float32)

        data.x = torch.cat([data.x, d_feat, is_near], dim=1)

        if add_blocks_np:
            add_blocks = [torch.from_numpy(b.astype(np.float32)) for b in add_blocks_np]
            data.x = torch.cat([data.x] + add_blocks, dim=1)

        for nm in ("x","y","pos","edge_attr","wall_n","wall_d"):
            _sanitize_(getattr(data, nm, None))

        return data

Dataset = GraphNpzDataset