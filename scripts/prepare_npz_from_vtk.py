#!/usr/bin/env python3
import os
import argparse
import meshio
import numpy as np
import torch
from torch_geometric.nn import knn_graph
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def process_vtk(path, k, vel_mode, vel_key_out="U", max_nodes=None):
    """
    Read VTK/VTU, optionally downsample, build k-NN graph, compute edge attrs, return dict.
    vel_mode: 'noisy' -> prefer U_noisy, 'clean' -> U, 'auto' -> U_noisy if present else U.
    """
    try:
        mesh = meshio.read(path)
    except Exception as e:
        logging.error(f"Error reading {path}: {e}")
        return None

    pos = torch.from_numpy(mesh.points.astype(np.float32))

    want_noisy = (vel_mode == "noisy") or (vel_mode == "auto")
    vel_key_in = None
    if want_noisy and "U_noisy" in mesh.point_data:
        vel_key_in = "U_noisy"
    elif "U" in mesh.point_data:
        if vel_mode == "noisy":
            logging.warning(f"'U_noisy' not found in {path}. Falling back to 'U'.")
        vel_key_in = "U"

    if vel_key_in is None:
        logging.warning(f"No suitable input velocity key in {path}. Skipping.")
        return None
    if vel_key_out not in mesh.point_data:
        logging.warning(f"Target velocity key '{vel_key_out}' not found in {path}. Skipping file.")
        return None

    x_in = torch.from_numpy(mesh.point_data[vel_key_in].astype(np.float32))
    y_out = torch.from_numpy(mesh.point_data[vel_key_out].astype(np.float32))

    num_nodes = pos.shape[0]
    if max_nodes is not None and num_nodes > max_nodes:
        perm = torch.randperm(num_nodes)
        idx = perm[:max_nodes]
        pos = pos[idx]
        x_in = x_in[idx]
        y_out = y_out[idx]
        logging.debug(f"Downsampled {os.path.basename(path)} from {num_nodes} to {max_nodes} nodes.")

    edge_index = knn_graph(pos, k=k, loop=False)

    row, col = edge_index
    diff = pos[row] - pos[col]
    dist = torch.norm(diff, p=2, dim=-1, keepdim=True)
    edge_attr = torch.cat([diff, dist], dim=-1)

    v_mag = torch.norm(y_out, p=2, dim=-1)
    v_mag_finite = v_mag[torch.isfinite(v_mag)]
    if v_mag_finite.numel() > 0:
        u_char = float(torch.quantile(v_mag_finite, 0.95).item()) + 1e-8
    else:
        u_char = 1.0
        logging.warning(f"No finite velocities in {os.path.basename(path)}. Using U_char=1.0.")

    return {
        "pos": pos.numpy(),
        "x": x_in.numpy(),
        "y": y_out.numpy(),
        "edge_index": edge_index.numpy(),
        "edge_attr": edge_attr.numpy(),
        "u_char": np.array(u_char, dtype=np.float32),
    }


def main():
    ap = argparse.ArgumentParser(description="Convert VTK/VTU to NPZ (GNN format).")
    ap.add_argument("--in-dir", required=True, help="Root with VTK/VTU files (will scan recursively if --recursive).")
    ap.add_argument("--out-dir", required=True, help="Output root for NPZ files.")
    ap.add_argument("--k", type=int, default=16, help="k for k-NN graph.")
    ap.add_argument("--max-nodes", type=int, default=None, help="Downsample to at most this many nodes.")
    ap.add_argument("--vel-key-out", default="U", help="Target velocity key (ground truth).")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subdirs.")
    ap.add_argument("--data-source", choices=["noisy", "clean", "auto"], default="auto",
                    help="Input velocity: 'noisy'->U_noisy, 'clean'->U, 'auto'->prefer U_noisy else U.")
    args = ap.parse_args()

    logging.info("Starting data preparation")
    logging.info(f"in={args.in_dir}  out={args.out_dir}  k={args.k}  max_nodes={args.max_nodes}  mode={args.data_source}")

    os.makedirs(args.out_dir, exist_ok=True)

    paths = []
    if args.recursive:
        for root, _, files in os.walk(args.in_dir):
            for fn in files:
                if fn.lower().endswith((".vtk", ".vtu")):
                    paths.append(os.path.join(root, fn))
    else:
        for fn in os.listdir(args.in_dir):
            if fn.lower().endswith((".vtk", ".vtu")):
                paths.append(os.path.join(args.in_dir, fn))

    if not paths:
        logging.error(f"No VTK/VTU files found under {args.in_dir}")
        return

    logging.info(f"Found {len(paths)} files.")

    for path in tqdm(paths, desc="Processing VTK files"):
        data = process_vtk(path, k=args.k, vel_mode=args.data_source,
                           vel_key_out=args.vel_key_out, max_nodes=args.max_nodes)
        if data is None:
            continue

        rel = os.path.relpath(path, args.in_dir)
        base, _ = os.path.splitext(rel)
        out_path = os.path.join(args.out_dir, base + ".npz")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez_compressed(out_path, **data)

    logging.info("Done.")


if __name__ == "__main__":
    main()