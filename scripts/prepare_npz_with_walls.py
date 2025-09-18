#!/usr/bin/env python3
import os, argparse, logging, numpy as np, torch, meshio
from tqdm import tqdm
from torch_geometric.nn import knn_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def _vtk_read_dataset(path):
    import vtk
    ext = os.path.splitext(path)[1].lower()
    if ext == ".vtu":
        r = vtk.vtkXMLUnstructuredGridReader()
    else:
        r = vtk.vtkDataSetReader()
    r.SetFileName(path); r.Update()
    return r.GetOutput()

def _vtk_build_surface(ds):
    import vtk
    gf = vtk.vtkGeometryFilter(); gf.SetInputData(ds); gf.Update()
    cl = vtk.vtkCleanPolyData(); cl.SetInputConnection(gf.GetOutputPort()); cl.PointMergingOn(); cl.Update()
    tri = vtk.vtkTriangleFilter(); tri.SetInputConnection(cl.GetOutputPort()); tri.Update()
    nrm = vtk.vtkPolyDataNormals(); nrm.SetInputConnection(tri.GetOutputPort())
    nrm.SetAutoOrientNormals(True); nrm.ConsistencyOn(); nrm.SplittingOff(); nrm.Update()
    return nrm.GetOutput()

def _fit_plane(P):
    C = P.mean(0)
    X = P - C
    _,_,Vt = np.linalg.svd(X, full_matrices=False)
    n = Vt[-1]; n /= np.linalg.norm(n) + 1e-12
    R = np.linalg.norm(X - np.outer(X @ n, n), axis=1).max()
    return C, n, float(R)

def _select_caps(Ps, Ns, q=0.01, angle_deg=20.0, plane_tol=0.02):
    C = Ps.mean(0); X = Ps - C
    _,_,Vt = np.linalg.svd(X, full_matrices=False)
    axes = [Vt[0], Vt[1], Vt[2]]
    cand = []
    cos_thr = np.cos(np.deg2rad(angle_deg))
    for a in axes:
        s = (Ps - C) @ a
        ql, qr = np.quantile(s, q), np.quantile(s, 1 - q)
        for mask in (s <= ql, s >= qr):
            Pi, Ni = Ps[mask], Ns[mask]
            if Pi.shape[0] < 50: continue
            C2, n, R = _fit_plane(Pi)
            d = np.abs((Pi - C2) @ n)
            d95 = np.percentile(d, 95)
            cosmed = np.median(np.abs((Ni @ n) / (np.linalg.norm(Ni, axis=1) + 1e-12)))
            flat = max(0.0, 1.0 - min(1.0, d95 / (plane_tol * max(R, 1e-12))))
            score = Pi.shape[0] * max(0.0, cosmed) * flat
            cand.append((score, mask, n))
    cand.sort(key=lambda z: z[0], reverse=True)
    sel = []
    for c in cand:
        if sel and (sel[0][1] & c[1]).sum() / min(sel[0][1].sum(), c[1].sum()) > 0.2:
            continue
        if sel:
            ang = np.degrees(np.arccos(np.clip(np.abs(sel[0][2] @ c[2]), -1, 1)))
            if ang < 20:
                continue
        sel.append(c)
        if len(sel) == 2: break
    if len(sel) < 2:
        return np.zeros(Ps.shape[0], dtype=bool)
    return sel[0][1] | sel[1][1]

def compute_wall_nodes(path, q=0.01, angle=20.0, plane_tol=0.02):
    """Zwraca (Pw,Nw) po odcięciu inlet/outlet."""
    import vtk
    from vtk.util import numpy_support as ns
    ds = _vtk_read_dataset(path)
    surf = _vtk_build_surface(ds)
    Ps = ns.vtk_to_numpy(surf.GetPoints().GetData()).astype(np.float32)
    Ns = ns.vtk_to_numpy(surf.GetPointData().GetNormals()).astype(np.float32)
    cap = _select_caps(Ps, Ns, q=q, angle_deg=angle, plane_tol=plane_tol)
    wall = ~cap
    return Ps[wall], Ns[wall]

def nearest_k(pos_t: torch.Tensor, Pw_t: torch.Tensor, k: int, chunk: int = 20000):
    N = pos_t.shape[0]
    idx_all = torch.empty((N, k), dtype=torch.long, device=pos_t.device)
    d_all = torch.empty((N, k), dtype=torch.float32, device=pos_t.device)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        dmat = torch.cdist(pos_t[s:e], Pw_t, p=2)
        d, idx = torch.topk(dmat, k, dim=1, largest=False)
        idx_all[s:e], d_all[s:e] = idx, d
    return idx_all, d_all

def char_velocity(y_out: torch.Tensor) -> float:
    v = torch.norm(y_out, dim=-1)
    v = v[torch.isfinite(v)]
    return float(torch.quantile(v, 0.95).item()) + 1e-8 if v.numel() else 1.0

def normalize_pos(pos: torch.Tensor):
    C = pos.mean(dim=0, keepdim=True)
    X = pos - C
    r = torch.linalg.vector_norm(X, dim=1)
    s = torch.quantile(r, 0.95) + 1e-12
    return (pos - C) / s, C.squeeze(0), float(s)

def pca_tube_features(pos: torch.Tensor):
    X, C, s = normalize_pos(pos)
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    v0, v1, v2 = Vh[0], Vh[1], Vh[2]
    d = (pos - pos.mean(0))
    u = (d @ v0)
    a = (d @ v1); b = (d @ v2)
    s_norm = u / (u.abs().max() + 1e-12)
    r = torch.sqrt(a * a + b * b)
    r_norm = r / (torch.quantile(r, 0.95) + 1e-12)
    theta = torch.atan2(b, a)
    feat = torch.stack([s_norm, r_norm, torch.cos(theta), torch.sin(theta)], dim=1)
    return feat

def fourier_pos_features(pos: torch.Tensor, num_bands: int):
    X, C, s = normalize_pos(pos)
    freqs = torch.tensor([np.pi * (2.0 ** k) for k in range(num_bands)], dtype=pos.dtype, device=pos.device)
    Xexp = X.unsqueeze(-1) * freqs
    sin = torch.sin(Xexp)
    cos = torch.cos(Xexp)
    feat = torch.cat([sin, cos], dim=2).reshape(pos.shape[0], -1)
    return feat

def laplacian_pe(edge_index: torch.Tensor, pos: torch.Tensor, K: int):
    try:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
    except Exception as e:
        logging.warning(f"[LAP-PE] SciPy not available: {e}; skipping.")
        return None
    i, j = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
    N = pos.shape[0]
    diff = (pos[i] - pos[j]).cpu().numpy()
    d = np.linalg.norm(diff, axis=1) + 1e-12
    sigma = np.quantile(d, 0.5) + 1e-12
    w = np.exp(-(d ** 2) / (sigma ** 2))
    A = sp.coo_matrix((w, (i, j)), shape=(N, N))
    A = A.maximum(A.T)
    deg = np.array(A.sum(1)).flatten()
    D_inv_sqrt = sp.diags(1.0 / np.sqrt(deg + 1e-12))
    L = sp.eye(N) - D_inv_sqrt @ A @ D_inv_sqrt
    try:
        vals, vecs = spla.eigsh(L, k=min(K + 1, N - 2), which='SM')
    except Exception as e:
        logging.warning(f"[LAP-PE] eigsh failed ({e}); using dense eigh (may be slow).")
        Ld = L.toarray()
        vals, vecs = np.linalg.eigh(Ld)
    if vecs.shape[1] >= 2:
        pe = vecs[:, 1:1 + K]
        pe = pe / (np.linalg.norm(pe, axis=0, keepdims=True) + 1e-12)
        return torch.from_numpy(pe.astype(np.float32))
    return None

def process_one(path, k, vel_mode, vel_key_out, max_nodes,
                with_walls, wall_mode, wall_nodes_root, wall_q, wall_k,
                cap_q, cap_angle, cap_plane_tol, export_mask_to_vtu,
                add_pca_tube, add_fourier, fourier_bands,
                add_lap_pe, lap_k):
    try:
        mesh = meshio.read(path)
    except Exception as e:
        logging.error(f"read error {path}: {e}"); return None, None
    pos = torch.from_numpy(mesh.points.astype(np.float32))
    want_noisy = (vel_mode in ("noisy","auto"))
    vel_in = None
    if want_noisy and "U_noisy" in mesh.point_data: vel_in = "U_noisy"
    elif "U" in mesh.point_data: vel_in = "U"
    if vel_mode == "noisy" and vel_in != "U_noisy":
        logging.warning(f"'U_noisy' missing in {path}, fallback to 'U'")
    if vel_in is None or vel_key_out not in mesh.point_data:
        logging.warning(f"skip {path} (missing U/U_noisy or target '{vel_key_out}')"); return None, None
    x_in = torch.from_numpy(mesh.point_data[vel_in].astype(np.float32))
    y_out = torch.from_numpy(mesh.point_data[vel_key_out].astype(np.float32))

    N0 = pos.shape[0]
    if max_nodes is not None and N0 > max_nodes:
        idx = torch.randperm(N0)[:max_nodes]
        pos, x_in, y_out = pos[idx], x_in[idx], y_out[idx]

    edge_index = knn_graph(pos, k=k, loop=False)
    row, col = edge_index
    diff = pos[row] - pos[col]
    dist = torch.norm(diff, dim=-1, keepdim=True)
    edge_attr = torch.cat([diff, dist], dim=-1)

    x_feats = [x_in]
    feat_spec = []

    if add_pca_tube:
        ft = pca_tube_features(pos)
        x_feats.append(ft)
        feat_spec.append(f"pca_tube(4)")

    if add_fourier:
        fpe = fourier_pos_features(pos, num_bands=fourier_bands)
        x_feats.append(fpe)
        feat_spec.append(f"fourier_pos(bands={fourier_bands})")

    if add_lap_pe:
        pe = laplacian_pe(edge_index, pos, K=lap_k)
        if pe is not None:
            x_feats.append(pe)
            feat_spec.append(f"lap_pe(K={pe.shape[1]})")
        else:
            logging.warning("[LAP-PE] skipped (no PE).")

    X = torch.cat(x_feats, dim=1)

    out = {
        "pos": pos.numpy(),
        "x": X.numpy(),
        "y": y_out.numpy(),
        "edge_index": edge_index.numpy(),
        "edge_attr": edge_attr.numpy(),
        "u_char": np.array(char_velocity(y_out), dtype=np.float32),
        "feat_spec": np.array("|".join(feat_spec), dtype=np.unicode_),
    }

    if with_walls:
        Pw, Nw = None, None
        if wall_mode == "precomputed":
            base = os.path.splitext(path)[0]
            guess = base + "_wall_nodes.npz"
            if wall_nodes_root:
                guess = os.path.join(wall_nodes_root, os.path.relpath(guess, start=os.path.commonpath([path])))
            if os.path.isfile(guess):
                z = np.load(guess); Pw, Nw = z["P"].astype(np.float32), z["N"].astype(np.float32)
            else:
                logging.warning(f"missing precomputed walls: {guess}; falling back to compute")
        if Pw is None:
            Pw, Nw = compute_wall_nodes(path, q=cap_q, angle=cap_angle, plane_tol=cap_plane_tol)

        if Pw.size == 0:
            logging.warning(f"no wall nodes after cap removal: {path}")
        else:
            Pw_t = torch.from_numpy(Pw); Nw_t = torch.from_numpy(Nw)
            idx1, d1 = nearest_k(pos, Pw_t, 1)
            idxK, dK = nearest_k(pos, Pw_t, wall_k)
            r0 = torch.quantile(d1.view(-1), wall_q)
            near = (d1.view(-1) <= r0)
            n_wall = Nw_t[idx1.view(-1)]
            r = float(r0.item()) if r0.item() > 1e-12 else 1e-3
            w = torch.exp(-dK / (r + 1e-12))
            w = w / (w.sum(dim=1, keepdim=True) + 1e-12)
            Un_gt = torch.sum(y_out * n_wall, dim=1)

            out.update({
                "wall_n": n_wall.numpy().astype(np.float32),
                "wall_d": d1.view(-1).numpy().astype(np.float32),
                "wall_r0": np.array(float(r0.item()), dtype=np.float32),
                "wall_near_mask": near.numpy().astype(np.uint8),
                "wall_idx": idxK.numpy().astype(np.int64),
                "wall_w": w.numpy().astype(np.float32),
                "wall_Un_gt": Un_gt.numpy().astype(np.float32),
            })

            if export_mask_to_vtu:
                m = mesh
                N = m.points.shape[0]
                if N == out["pos"].shape[0]:
                    m.point_data["wall_d"] = out["wall_d"]
                    m.point_data["wall_r0"] = np.full((N,), out["wall_r0"], dtype=np.float32)
                    m.point_data["wall_near"] = out["wall_near_mask"]
                    m.point_data["wall_Un_gt"] = out["wall_Un_gt"]
                    m.point_data["wall_n"] = out["wall_n"]
                    base, ext = os.path.splitext(path)
                    out_vtu = base + "_with_wallmask" + (".vtu" if ext.lower()==".vtu" else ext)
                    meshio.write(out_vtu, m)
                else:
                    logging.warning("VTU debug skipped (downsampling changed N).")

    return out, {"Pw": Pw if with_walls else None, "Nw": Nw if with_walls else None}

def main():
    ap = argparse.ArgumentParser(description="VTK/VTU → NPZ z polami ścian + opcjonalne featury (PCA-tube / Fourier / Lap-PE).")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--vel-key-out", default="U")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--data-source", choices=["noisy","clean","auto"], default="auto")
    ap.add_argument("--with-walls", action="store_true")
    ap.add_argument("--wall-mode", choices=["precomputed","compute"], default="precomputed")
    ap.add_argument("--wall-nodes-root", type=str, default=None)
    ap.add_argument("--wall-q", type=float, default=0.05)
    ap.add_argument("--wall-k", type=int, default=3)
    ap.add_argument("--cap-q", type=float, default=0.01)
    ap.add_argument("--cap-angle", type=float, default=20.0)
    ap.add_argument("--cap-plane-tol", type=float, default=0.02)
    ap.add_argument("--add-pca-tube", action="store_true", help="Doklej 4D: s_norm, r_norm, cosθ, sinθ")
    ap.add_argument("--add-fourier", action="store_true", help="Doklej Fourier PE z pozycji (sin/cos)")
    ap.add_argument("--fourier-bands", type=int, default=6, help="Liczba pasm dla Fourier PE (domyślnie 6)")
    ap.add_argument("--add-lap-pe", action="store_true", help="Doklej K wektorów własnych Laplasjanu grafu")
    ap.add_argument("--lap-k", type=int, default=8, help="K (liczba składowych Lap-PE)")
    ap.add_argument("--export-wallmask-vtu", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    paths=[]
    if args.recursive:
        for root,_,fs in os.walk(args.in_dir):
            for fn in fs:
                if fn.lower().endswith((".vtk",".vtu")):
                    paths.append(os.path.join(root, fn))
    else:
        for fn in os.listdir(args.in_dir):
            if fn.lower().endswith((".vtk",".vtu")):
                paths.append(os.path.join(args.in_dir, fn))
    if not paths:
        logging.error("Brak plików VTK/VTU."); return

    logging.info(f"files={len(paths)}  with_walls={args.with_walls}  mode={args.wall_mode}")

    for p in tqdm(paths, desc="Processing"):
        data, _ = process_one(
            p, k=args.k, vel_mode=args.data_source, vel_key_out=args.vel_key_out, max_nodes=args.max_nodes,
            with_walls=args.with_walls, wall_mode=args.wall_mode, wall_nodes_root=args.wall_nodes_root,
            wall_q=args.wall_q, wall_k=args.wall_k, cap_q=args.cap_q, cap_angle=args.cap_angle,
            cap_plane_tol=args.cap_plane_tol, export_mask_to_vtu=args.export_wallmask_vtu,
            add_pca_tube=args.add_pca_tube, add_fourier=args.add_fourier, fourier_bands=args.fourier_bands,
            add_lap_pe=args.add_lap_pe, lap_k=args.lap_k
        )
        if data is None:
            continue
        rel = os.path.relpath(p, args.in_dir)
        base,_ = os.path.splitext(rel)
        out_path = os.path.join(args.out_dir, base + ".npz")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez_compressed(out_path, **data)

    logging.info("Done.")

if __name__ == "__main__":
    main()