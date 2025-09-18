import os
import argparse
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

warnings.filterwarnings("once", message="`torch.cuda.amp.GradScaler")
warnings.filterwarnings("once", message="`torch.cuda.amp.autocast")

def _try_imports():
    Dataset = None
    Model = None
    exporter = None
    metrics = {}
    errs = []

    for imp in [
        ("flowgat_velocity.dataset", "FlowGNN_Dataset"),
        ("flowgat_velocity.dataset", "GraphNpzDataset"),
        ("dataset", "FlowGNN_Dataset"),
        ("dataset", "GraphNpzDataset"),
    ]:
        try:
            mod = __import__(imp[0], fromlist=[imp[1]])
            Dataset = getattr(mod, imp[1])
            break
        except Exception as e:
            errs.append(f"Dataset import failed: {imp} -> {e!r}")

    for imp in [
        ("flowgat_velocity.model", "GAT_HE"),
        ("flowgat_velocity.model", "GATv3"),
        ("model", "GAT_HE"),
        ("model", "GATv3"),
    ]:
        try:
            mod = __import__(imp[0], fromlist=[imp[1]])
            Model = getattr(mod, imp[1])
            break
        except Exception as e:
            errs.append(f"Model import failed: {imp} -> {e!r}")

    for imp in [
        ("flowgat_velocity.utils.vtk_io", "save_points_vtu_extended"),
        ("flowgat_velocity.vtk_writer", "export_vtu"),
        ("flowgat_velocity.vtk_writer", "export_to_vtk"),
        ("utils.vtk_io", "save_points_vtu_extended"),
        ("vtk_writer", "export_vtu"),
        ("vtk_writer", "export_to_vtk"),
    ]:
        try:
            mod = __import__(imp[0], fromlist=[imp[1]])
            exporter = getattr(mod, imp[1])
            break
        except Exception as e:
            errs.append(f"VTK export import failed: {imp} -> {e!r}")

    for name in ["ewrmse_he", "pp_at_rel", "compute_divergence_metrics"]:
        for imp in [("flowgat_velocity.metrics", name), ("metrics", name)]:
            try:
                mod = __import__(imp[0], fromlist=[imp[1]])
                metrics[name] = getattr(mod, imp[1])
                break
            except Exception:
                pass

    return Dataset, Model, exporter, metrics, errs

Dataset, Model, VTK_EXPORT, METRICS, _IMPORT_LOG = _try_imports()

def load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def get_cfg(args) -> dict:
    cfg = load_yaml(args.config)

    cfg.setdefault("logging", {})
    cfg["logging"].setdefault("project", "flowgat-velocity")
    cfg["logging"].setdefault("run_name", "hv-master")
    cfg["logging"].setdefault("wandb_dir", os.environ.get("WANDB_DIR", "./wandb_logs"))

    cfg.setdefault("data", {})
    cfg["data"].setdefault("train_dir", "data/train_npz/noisy")
    cfg["data"].setdefault("val_dir", "data/val_npz/noisy")
    cfg["data"].setdefault("u_char", 1.0)

    cfg.setdefault("training", {})
    T = cfg["training"]
    T.setdefault("epochs", 500)
    T.setdefault("batch_size", 1)
    T.setdefault("num_workers", 4)
    T.setdefault("amp", True)
    T.setdefault("fsdp", False)
    T.setdefault("lr", 1e-3)
    T.setdefault("weight_decay", 0.0)
    T.setdefault("max_grad_norm", 5.0)
    T.setdefault("cosine_t_max", 200)
    T.setdefault("export_every", 20)

    T.setdefault("hv", {})
    HV = T["hv"]
    HV.setdefault("p", 2.0)
    HV.setdefault("min_weight", 1.0)
    HV.setdefault("max_weight", 50.0)
    HV.setdefault("he_percentile", 0.8)
    HV.setdefault("rel_tol", 0.10)
    HV.setdefault("near_wall_boost", 1.0)

    cfg.setdefault("physics", {})
    P = cfg["physics"]
    P.setdefault("monitor_divergence", True)
    P.setdefault("tau_abs_nd", 1e-3)
    P.setdefault("use_baseline_true", False)
    P.setdefault("log_histogram", False)
    P.setdefault("use_inv_r_weight", True)
    P.setdefault("k_div", None)
    P.setdefault("ns", {})
    NS = P["ns"]
    NS.setdefault("use_div", True)
    NS.setdefault("lambda_div", 0.5)
    NS.setdefault("warmup_epochs", 50)
    NS.setdefault("reg_eps", 1e-8)
    NS.setdefault("near_wall_factor", 1.2)

    cfg.setdefault("model", {})
    M = cfg["model"]
    M.setdefault("node_in", None)
    M.setdefault("edge_in", None)
    M.setdefault("hidden", 256)
    M.setdefault("heads", 4)
    M.setdefault("out", 3)
    M.setdefault("layers", 8)
    M.setdefault("dropout", 0.1)
    M.setdefault("attn_bias_beta", 1.5)

    return cfg

def ddp_env():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ.get("LOCAL_RANK", 0))
    return None

def ddp_setup():
    env = ddp_env()
    if env is None:
        return None
    rank, world_size, local_rank = env
    dist.init_process_group(backend="nccl", timeout=torch.distributed.constants.default_pg_timeout)
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank

def ddp_cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

def maybe_fsdp_wrap(model: nn.Module, use_fsdp: bool) -> nn.Module:
    if not use_fsdp:
        return model
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp.wrap import default_auto_wrap_policy
        return FSDP(
            model.cuda(),
            auto_wrap_policy=lambda m, r, n: default_auto_wrap_policy(m, r, n, min_num_params=1_000_000),
        )
    except Exception as e:
        print(f"[FSDP] fallback: {e}")
        return model

def compute_velocity_weights(y: torch.Tensor, u_char: float, p: float, w_min: float, w_max: float) -> torch.Tensor:
    with torch.no_grad():
        speed = torch.linalg.vector_norm(y, ord=2, dim=-1)
        w = (speed / max(u_char, 1e-6)).pow(p)
        if w_min is not None:
            w = torch.maximum(w, torch.tensor(w_min, device=w.device, dtype=w.dtype))
        if w_max is not None:
            w = torch.minimum(w, torch.tensor(w_max, device=w.device, dtype=w.dtype))
    return w

def weighted_vector_mse(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    err2 = (pred - target) ** 2
    per_node = err2.sum(dim=-1)
    denom = torch.clamp(w.sum(), min=1e-8)
    return (per_node * w).sum() / denom

def _divergence_loss(batch, u_pred, u_char: float,
                     reg_eps: float = 1e-8,
                     near_wall_factor: float = 1.0,
                     return_fields: bool = False):
    """
    Least-squares ∇u na węźle z sąsiadów: solve(M G = B), div = tr(G).
    Skala bezwymiarowa: div_nd = (Lc/Uc) * div, Lc ~ median(|edge|).
    """
    pos = batch.pos
    ei = batch.edge_index
    i, j = ei[0], ei[1]

    dr = pos[j] - pos[i]
    du = u_pred[j] - u_pred[i]
    r2 = (dr * dr).sum(dim=1) + 1e-12
    w = 1.0 / r2

    N = pos.shape[0]
    M = torch.zeros((N, 3, 3), device=pos.device, dtype=pos.dtype)
    B = torch.zeros((N, 3, 3), device=pos.device, dtype=pos.dtype)

    outer = dr.unsqueeze(2) * dr.unsqueeze(1)
    M.index_add_(0, i, outer * w.view(-1, 1, 1))

    for comp in range(3):
        rhs = dr * (w * du[:, comp]).unsqueeze(1)
        B[:, comp, :].index_add_(0, i, rhs)

    I = torch.eye(3, device=pos.device, dtype=pos.dtype).unsqueeze(0)
    M = M + reg_eps * I
    try:
        G = torch.linalg.solve(M, B)
    except RuntimeError:
        G = torch.linalg.pinv(M) @ B

    div = G[:, 0, 0] + G[:, 1, 1] + G[:, 2, 2]

    if hasattr(batch, "edge_attr") and batch.edge_attr.shape[1] >= 4:
        Lc = torch.quantile(batch.edge_attr[:, 3], 0.5)
    else:
        Lc = torch.quantile(r2.sqrt(), 0.5)
    div_nd = (Lc / max(float(u_char), 1e-8)) * div

    if near_wall_factor != 1.0 and hasattr(batch, "x") and batch.x.shape[1] >= 5:
        is_near = batch.x[:, -1].float()
        w_node = 1.0 + (near_wall_factor - 1.0) * is_near
    else:
        w_node = torch.ones_like(div_nd)

    loss = (w_node * (div_nd ** 2)).mean()

    info = {
        "phys/div_loss": float(loss.detach().cpu().item()),
        "phys/div_rmse_nd": float(torch.sqrt((div_nd ** 2).mean()).detach().cpu().item()),
        "phys/div_mean_nd": float(div_nd.abs().mean().detach().cpu().item()),
    }
    return (loss, info, div_nd if return_fields else None)

class _WandbNull:
    def __init__(self): pass
    def init(self, *a, **k): return self
    def log(self, *a, **k): pass
    def finish(self): pass
    def __getattr__(self, name): return self

def setup_wandb(cfg: dict):
    try:
        import wandb
        os.makedirs(cfg["logging"]["wandb_dir"], exist_ok=True)
        os.environ.setdefault("WANDB_DIR", cfg["logging"]["wandb_dir"])
        wandb.init(project=cfg["logging"]["project"], name=cfg["logging"]["run_name"], config=cfg)
        return wandb
    except Exception as e:
        print(f"[wandb] disabled: {e}")
        return _WandbNull()

def build_dataloaders(cfg: dict, rank_ws: Optional[Tuple[int, int, int]]):
    if Dataset is None:
        raise ImportError("No Dataset.\n" + "\n".join(_IMPORT_LOG))

    train_ds = Dataset(cfg["data"]["train_dir"])
    val_ds = Dataset(cfg["data"]["val_dir"])

    ddp = rank_ws is not None
    if ddp:
        rank, world_size, _ = rank_ws
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle = True

    try:
        from torch_geometric.loader import DataLoader
    except Exception:
        from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=shuffle,
        num_workers=cfg["training"]["num_workers"], sampler=train_sampler, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=max(1, cfg["training"]["num_workers"] // 2), sampler=val_sampler, pin_memory=True
    )
    return train_loader, val_loader, train_ds, val_ds

def ddp_main_rank():
    env = ddp_env()
    return (env is None) or (env and env[0] == 0)

def export_vtu_safe(save_dir, epoch_idx, val_batch_idx, batch, pred, ref, weights, hit_mask, missed_he_mask, **kw):
    if VTK_EXPORT is None:
        if ddp_main_rank():
            print("[VTK] exporter not found; skip")
        return
    try:
        pos = getattr(batch, "pos", None)
        bidx = getattr(batch, "batch", None)
        if pos is None or bidx is None:
            return
        VTK_EXPORT(
            pos=pos.detach().cpu().numpy(),
            true_vel=ref.detach().cpu().numpy(),
            pred_vel=pred.detach().cpu().numpy(),
            w_node=weights.detach().cpu().numpy(),
            batch=bidx.detach().cpu().numpy(),
            save_dir=save_dir,
            epoch=epoch_idx,
            global_idx=val_batch_idx,
            hit_mask=hit_mask.detach().cpu().numpy(),
            missed_he_mask=missed_he_mask.detach().cpu().numpy(),
            **kw,
        )
    except Exception as e:
        import traceback
        if ddp_main_rank():
            print(f"[VTK] export failed: {e}\n{traceback.format_exc()}")

def ewrmse_he_fallback(pred: torch.Tensor, ref: torch.Tensor, he_mask: torch.Tensor) -> float:
    err2 = (pred - ref) ** 2
    per_node = err2.sum(dim=-1)
    denom = max(int(he_mask.sum().item()), 1)
    return float(torch.sqrt((per_node * he_mask).sum() / denom).item())

def pp_at_rel_fallback(pred: torch.Tensor, ref: torch.Tensor, he_mask: torch.Tensor, rel_tol: float) -> float:
    diff = torch.linalg.vector_norm(pred - ref, dim=-1)
    base = torch.clamp(torch.linalg.vector_norm(ref, dim=-1), min=1e-6)
    rel = diff / base
    ok = ((rel <= rel_tol) & (he_mask.bool())).float()
    denom = max(int(he_mask.sum().item()), 1)
    return float(ok.sum().item() / denom)

def compute_he_mask(y: torch.Tensor, he_percentile: float) -> torch.Tensor:
    speed = torch.linalg.vector_norm(y, dim=-1)
    if speed.numel() == 0:
        return torch.zeros_like(speed, dtype=torch.bool)
    q = torch.quantile(speed, he_percentile)
    return speed >= q

def run(cfg: dict):
    rank_ws = ddp_setup()
    main_rank = (rank_ws is None) or (rank_ws and rank_ws[0] == 0)
    wandb = setup_wandb(cfg) if main_rank else _WandbNull()

    train_loader, val_loader, train_ds, _ = build_dataloaders(cfg, rank_ws)

    try:
        probe = train_ds[0]
        if cfg["model"]["node_in"] is None:
            cfg["model"]["node_in"] = int(probe.x.shape[1])
        if cfg["model"]["edge_in"] is None and hasattr(probe, "edge_attr"):
            cfg["model"]["edge_in"] = int(probe.edge_attr.shape[1])
    except Exception:
        pass

    if Model is None:
        raise ImportError("No model.\n" + "\n".join(_IMPORT_LOG))

    model = Model(
        node_in=cfg["model"]["node_in"],
        edge_in=cfg["model"]["edge_in"],
        hidden=cfg["model"]["hidden"],
        out=cfg["model"]["out"],
        heads=cfg["model"]["heads"],
        **{k: v for k, v in {
            "layers": cfg["model"]["layers"],
            "dropout": cfg["model"]["dropout"],
            "consts": type("C", (), {
                "ATTN_BIAS_BETA": cfg["model"]["attn_bias_beta"],
                "GAT_LAYERS": cfg["model"]["layers"],
                "DROPOUT": cfg["model"]["dropout"],
            })()
        }.items() if k in Model.__init__.__code__.co_varnames}
    )

    use_fsdp = bool(cfg["training"]["fsdp"])
    if rank_ws:
        if hasattr(torch.cuda, "setDevice"):
            torch.cuda.setDevice(rank_ws[2])
        else:
            torch.cuda.set_device(rank_ws[2])
        model = model.cuda()
        if use_fsdp:
            model = maybe_fsdp_wrap(model, use_fsdp=True)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        if use_fsdp and device == "cuda":
            model = maybe_fsdp_wrap(model, use_fsdp=True)

    opt = AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=cfg["training"]["cosine_t_max"], eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["training"]["amp"]))

    ckpt_dir = os.path.join(cfg["logging"]["wandb_dir"], "checkpoints")
    if main_rank:
        os.makedirs(ckpt_dir, exist_ok=True)

    best = {"pp": -1.0, "loss": float("inf"), "epoch_pp": 0, "epoch_loss": 0}

    def _model_state_dict(m: nn.Module):
        return m.module.state_dict() if hasattr(m, "module") else m.state_dict()

    def _save_ckpt(tag: str, epoch_i: int, val_pp: float, val_ew: float, val_l: float):
        path = os.path.join(ckpt_dir, f"{tag}.pt")
        payload = {
            "model_state": _model_state_dict(model),
            "cfg": cfg,
            "model_kwargs": {
                "node_in": cfg["model"]["node_in"],
                "edge_in": cfg["model"]["edge_in"],
                "hidden":  cfg["model"]["hidden"],
                "out":     cfg["model"]["out"],
                "heads":   cfg["model"]["heads"],
                "layers":  cfg["model"]["layers"],
                "dropout": cfg["model"]["dropout"],
                "attn_bias_beta": cfg["model"]["attn_bias_beta"],
            },
            "epoch": epoch_i,
            "val": {"pp_at_rel": float(val_pp), "ewrmse_he": float(val_ew), "loss": float(val_l)},
        }
        torch.save(payload, path)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        if rank_ws:
            try:
                train_loader.sampler.set_epoch(epoch)
            except Exception:
                pass

        train_loss, n_train = 0.0, 0

        for batch in train_loader:
            if hasattr(batch, "to"):
                batch = batch.to(next(model.parameters()).device)

            y = getattr(batch, "y", None)
            if y is None:
                raise RuntimeError("Batch without 'y'.")

            w = compute_velocity_weights(
                y, u_char=float(cfg["data"]["u_char"]),
                p=float(cfg["training"]["hv"]["p"]),
                w_min=float(cfg["training"]["hv"]["min_weight"]),
                w_max=float(cfg["training"]["hv"]["max_weight"]),
            )
            nb = float(cfg["training"]["hv"].get("near_wall_boost", 1.0))
            if nb != 1.0 and hasattr(batch, "has_walls") and bool(batch.has_walls.any()):
                is_near = batch.x[:, -1].float()
                w = w * (1.0 + (nb - 1.0) * is_near)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg["training"]["amp"])):
                try:
                    pred = model(batch, w)
                except TypeError:
                    pred = model(batch)

                loss = weighted_vector_mse(pred, y, w)

                ns_cfg = cfg["physics"]["ns"]
                if ns_cfg.get("use_div", True):
                    lam = float(ns_cfg.get("lambda_div", 0.5))
                    warm = int(ns_cfg.get("warmup_epochs", 0))
                    scale = min(1.0, epoch / max(1, warm)) if warm > 0 else 1.0
                    div_loss, _, _ = _divergence_loss(
                        batch, pred, u_char=float(cfg["data"]["u_char"]),
                        reg_eps=float(ns_cfg.get("reg_eps", 1e-8)),
                        near_wall_factor=float(ns_cfg.get("near_wall_factor", 1.0)),
                        return_fields=False,
                    )
                    loss = loss + (lam * scale) * div_loss

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
            scaler.step(opt)
            scaler.update()

            train_loss += float(loss.detach().item()) * y.shape[0]
            n_train += y.shape[0]

        train_loss = train_loss / max(n_train, 1)
        sched.step()

        model.eval()
        val_loss = 0.0
        n_val = 0
        val_ewrmse = 0.0
        val_pp = 0.0
        div_metrics = {}

        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if hasattr(batch, "to"):
                    batch = batch.to(next(model.parameters()).device)
                y = getattr(batch, "y", None)
                if y is None:
                    continue

                w = compute_velocity_weights(
                    y, u_char=float(cfg["data"]["u_char"]),
                    p=float(cfg["training"]["hv"]["p"]),
                    w_min=float(cfg["training"]["hv"]["min_weight"]),
                    w_max=float(cfg["training"]["hv"]["max_weight"]),
                )
                nb = float(cfg["training"]["hv"].get("near_wall_boost", 1.0))
                if nb != 1.0 and hasattr(batch, "has_walls") and bool(batch.has_walls.any()):
                    is_near = batch.x[:, -1].float()
                    w = w * (1.0 + (nb - 1.0) * is_near)

                try:
                    pred = model(batch, w)
                except TypeError:
                    pred = model(batch)

                loss = weighted_vector_mse(pred, y, w)

                ns_cfg = cfg["physics"]["ns"]
                div_for_vtu = {}
                if ns_cfg.get("use_div", True):
                    lam = float(ns_cfg.get("lambda_div", 0.5))
                    div_loss, div_info, div_nd = _divergence_loss(
                        batch, pred, u_char=float(cfg["data"]["u_char"]),
                        reg_eps=float(ns_cfg.get("reg_eps", 1e-8)),
                        near_wall_factor=float(ns_cfg.get("near_wall_factor", 1.0)),
                        return_fields=True,
                    )
                    loss = loss + lam * div_loss
                    div_metrics.update(div_info)
                    div_for_vtu["div_pred_nd"] = div_nd.detach().cpu().numpy()

                val_loss += float(loss.item()) * y.shape[0]
                n_val += y.shape[0]

                he_mask = compute_he_mask(y, he_percentile=float(cfg["training"]["hv"]["he_percentile"]))
                if "ewrmse_he" in METRICS:
                    val_ewrmse += float(METRICS["ewrmse_he"](pred, y, he_mask)) * y.shape[0]
                else:
                    val_ewrmse += ewrmse_he_fallback(pred, y, he_mask) * y.shape[0]
                if "pp_at_rel" in METRICS:
                    val_pp += float(METRICS["pp_at_rel"](pred, y, he_mask, float(cfg["training"]["hv"]["rel_tol"]))) * y.shape[0]
                else:
                    val_pp += pp_at_rel_fallback(pred, y, he_mask, float(cfg["training"]["hv"]["rel_tol"])) * y.shape[0]

                if cfg["physics"]["monitor_divergence"] and "compute_divergence_metrics" in METRICS:
                    dm = METRICS["compute_divergence_metrics"](
                        pred, y, batch.pos, batch.edge_index, batch.batch,
                        U_char=float(cfg["data"]["u_char"]),
                        he_mask=he_mask,
                        cfg_phys=cfg["physics"],
                    )
                    for k, v in dm.items():
                        if "raw_" not in k and "hist_" not in k:
                            div_metrics[k] = v
                    div_for_vtu.update({
                        "div_pred": dm.get("raw_div_pred"),
                        "div_pred_nd": dm.get("raw_div_pred_nd", div_for_vtu.get("div_pred_nd", None)),
                        "div_true": dm.get("raw_div_true"),
                        "div_true_nd": dm.get("raw_div_true_nd"),
                    })

                if main_rank and (epoch % int(cfg["training"]["export_every"]) == 0) and i == 0:
                    diff_norm = torch.linalg.vector_norm(pred - y, dim=-1)
                    ref_norm = torch.clamp(torch.linalg.vector_norm(y, dim=-1), min=1e-6)
                    rel = diff_norm / ref_norm
                    rel_tol = float(cfg["training"]["hv"]["rel_tol"])
                    hit_mask = (rel <= rel_tol)
                    missed_he_mask = (rel > rel_tol) & he_mask.bool()
                    export_vtu_safe(
                        save_dir=os.path.join(cfg["logging"]["wandb_dir"], "vtk_exports"),
                        epoch_idx=epoch,
                        val_batch_idx=i,
                        batch=batch,
                        pred=pred,
                        ref=y,
                        weights=w,
                        hit_mask=hit_mask,
                        missed_he_mask=missed_he_mask,
                        **div_for_vtu,
                    )

        val_loss = val_loss / max(n_val, 1)
        val_ewrmse = val_ewrmse / max(n_val, 1)
        val_pp = val_pp / max(n_val, 1)

        if main_rank:
            try:
                import wandb
                log_dict = {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/ewrmse_he": val_ewrmse,
                    "val/pp_at_rel": val_pp,
                    "lr": sched.get_last_lr()[0] if hasattr(sched, "get_last_lr") else opt.param_groups[0]["lr"],
                }
                for k, v in (div_metrics or {}).items():
                    if "raw_" not in k and "hist_" not in k:
                        log_dict[k] = v
                print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4e} | Val Loss: {val_loss:.4e} | "
                      f"EWRMSE_HE: {val_ewrmse:.3f} | PP@rel: {val_pp:.3f} | "
                      f"Div RMSE_ND: {log_dict.get('phys/div_rmse_nd', float('nan')):.3f}")
                wandb.log(log_dict)
            except Exception:
                pass

            _save_ckpt("last", epoch, val_pp, val_ewrmse, val_loss)

            if val_pp > best["pp"]:
                best["pp"] = float(val_pp)
                best["epoch_pp"] = epoch
                _save_ckpt("best_pp", epoch, val_pp, val_ewrmse, val_loss)
                print(f"[ckpt] New best PP@rel={val_pp:.4f} at epoch {epoch} → saved best_pp.pt")

            if val_loss < best["loss"]:
                best["loss"] = float(val_loss)
                best["epoch_loss"] = epoch
                _save_ckpt("best_loss", epoch, val_pp, val_ewrmse, val_loss)
                print(f"[ckpt] New best Val Loss={val_loss:.6f} at epoch {epoch} → saved best_loss.pt")

    if main_rank:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass
    ddp_cleanup()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Ścieżka do pliku YAML z konfiguracją")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = get_cfg(args)
    run(cfg)

if __name__ == "__main__":
    main()