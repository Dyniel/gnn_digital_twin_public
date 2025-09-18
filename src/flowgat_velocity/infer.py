import os, argparse, glob, torch
from torch_geometric.data import Data
import numpy as np

def load_npz(path):
    d = np.load(path)
    x = torch.from_numpy(d["x"]).float()
    edge_index = torch.from_numpy(d["edge_index"]).long()
    edge_attr = torch.from_numpy(d["edge_attr"]).float() if "edge_attr" in d else None
    pos = torch.from_numpy(d["pos"]).float() if "pos" in d else x[:, :3]
    y = torch.from_numpy(d["y"]).float() if "y" in d else None
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pos=pos, y=y)

from flowgat_velocity.utils.vtk_io import save_points_vtu_extended
from flowgat_velocity.metrics import compute_divergence_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to model weights .pt (state_dict)")
    ap.add_argument("--data", required=True, help="Path to .npz file or directory with .npz")
    ap.add_argument("--out", required=True, help="Output directory for VTU files")
    ap.add_argument("--amp", action="store_true", help="Use autocast fp16 for speed")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    from flowgat_velocity.model import GAT_HE as Model

    files = [args.data] if args.data.endswith(".npz") else sorted(glob.glob(os.path.join(args.data, "*.npz")))
    if not files:
        raise RuntimeError("No .npz files found in --data")

    first = load_npz(files[0])
    node_in = first.x.size(-1)
    edge_in = first.edge_attr.size(-1) if first.edge_attr is not None else 0

    model = Model(node_in=node_in, edge_in=edge_in, hidden=128, out=3, heads=4, layers=6, dropout=0.0, use_checkpoint=False)
    sd = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(sd, strict=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    physics_cfg = {
        'monitor_divergence': True,
        'use_baseline_true': True,
        'use_inv_r_weight': True,
        'k_div': None,
        'tau_abs_nd': 1e-3,
        'log_histogram': False,
    }
    u_char_mock = 1.0

    for i, p in enumerate(files):
        data = load_npz(p).to(device)
        with torch.inference_mode():
            if args.amp and device == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    pred = model(data).float()
            else:
                pred = model(data)

        div_metrics = {}
        div_for_vtu = {}
        if physics_cfg['monitor_divergence']:
            div_metrics = compute_divergence_metrics(
                pred, data.y, data.pos, data.edge_index, data.batch,
                U_char=u_char_mock,
                he_mask=None,
                cfg_phys=physics_cfg,
            )
            div_for_vtu = {
                "div_pred": div_metrics.get("raw_div_pred"),
                "div_pred_nd": div_metrics.get("raw_div_pred_nd"),
                "div_true": div_metrics.get("raw_div_true"),
                "div_true_nd": div_metrics.get("raw_div_true_nd"),
            }

        pos_np = data.pos.detach().cpu().numpy()
        pred_np = pred.detach().cpu().numpy()
        true_np = data.y.detach().cpu().numpy() if data.y is not None else np.zeros_like(pred_np)

        num_nodes = pos_np.shape[0]
        dummy_weights = np.ones(num_nodes, dtype=np.float32)
        dummy_batch_idx = np.zeros(num_nodes, dtype=np.int32)
        dummy_mask = np.zeros(num_nodes, dtype=bool)

        out_path_dir = os.path.join(args.out)

        save_points_vtu_extended(
            pos=pos_np,
            true_vel=true_np,
            pred_vel=pred_np,
            w_node=dummy_weights,
            batch=dummy_batch_idx,
            save_dir=out_path_dir,
            epoch=0,
            global_idx=i,
            hit_mask=dummy_mask,
            missed_he_mask=dummy_mask,
            **div_for_vtu,
        )
        out_filename = os.path.join(out_path_dir, f"sample_{i:04d}_e000.vtu")
        print(f"[infer] wrote: {out_filename}")

if __name__ == "__main__":
    main()