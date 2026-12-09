import os
import sys

# Ensure training_utils.py is importable from parent directory or ML_TRAINING_DIR
_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_PARENT_DIR, os.getenv("ML_TRAINING_DIR")):
    if _p and os.path.exists(os.path.join(_p, "training_utils.py")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
        break

import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from training_utils import (
    build_oof_dataframe,
    compute_race_metrics,
    detect_feature_set_from_parquet,
    get_feature_columns,
    load_and_split_dataset,
    race_normalize_scores,
    run_cli_training,
    save_model_artifacts,
)

MODEL_LABEL = "TabNet"
MODEL_PREFIX = "tabnet"


class ONNXSparsemax(nn.Module):
    """Pure PyTorch tensor implementation of Sparsemax that traces cleanly to ONNX."""

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        z = input_tensor - input_tensor.max(dim=self.dim, keepdim=True)[0]
        zs = torch.sort(z, descending=True, dim=self.dim)[0]

        dim_size = z.size(self.dim)
        range_vec = torch.arange(
            1, dim_size + 1, device=z.device, dtype=z.dtype
        )
        view_shape = [1] * z.dim()
        view_shape[self.dim] = dim_size
        k = range_vec.view(*view_shape)

        cumsum_zs = torch.cumsum(zs, dim=self.dim)
        is_gt = (1.0 + k * zs) > cumsum_zs
        k_max = torch.sum(
            is_gt.to(z.dtype), dim=self.dim, keepdim=True
        ).clamp(min=1.0)

        k_idx = (k_max.to(torch.long) - 1).clamp(min=0)
        cumsum_k = torch.gather(cumsum_zs, self.dim, k_idx)
        tau = (cumsum_k - 1.0) / k_max

        return torch.clamp(z - tau, min=0.0)


def move_all_tensors_to_cpu(module: nn.Module):
    """Moves unregistered tensor attributes (e.g., TabNet's group_matrix) to CPU recursively."""
    module.cpu()
    for attr_name, attr_val in list(module.__dict__.items()):
        if isinstance(attr_val, torch.Tensor) and attr_val.device.type != "cpu":
            setattr(module, attr_name, attr_val.detach().cpu())
    for child in module.children():
        move_all_tensors_to_cpu(child)


def replace_sparsemax_for_onnx(module: nn.Module):
    """Replaces pytorch-tabnet's custom autograd Sparsemax/Entmax15 modules in-place."""
    for name, child in module.named_children():
        cls_name = child.__class__.__name__.lower()
        if "sparsemax" in cls_name or "entmax" in cls_name:
            setattr(module, name, ONNXSparsemax(dim=-1))
        else:
            replace_sparsemax_for_onnx(child)


class TabNetONNXWrapper(nn.Module):
    """Wraps z-score scaling and TabNet forward pass into a single ONNX-exportable module."""

    def __init__(
        self, tabnet_network: nn.Module, mean: np.ndarray, std: np.ndarray
    ):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer(
            "std", torch.tensor(np.where(std == 0, 1.0, std), dtype=torch.float32)
        )
        self.network = tabnet_network

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        logits, _ = self.network(x_norm)
        return torch.softmax(logits, dim=-1)[:, 1:2]


def add_tabnet_args(parser):
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8192)


def train_single_parquet(parquet_path: str, training_dir: str, args):
    use_cuda = torch.cuda.is_available()
    device_name = "cuda" if use_cuda else "cpu"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        print(f"[TabNet] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[TabNet] CUDA not available, falling back to CPU.")

    feature_set = (
        detect_feature_set_from_parquet(parquet_path)
        if args.feature_set == "auto"
        else args.feature_set
    )
    feature_cols = get_feature_columns(feature_set)

    base_name = f"{MODEL_PREFIX}_{feature_set}_{args.train_start}_{args.val_year}"
    model_name = f"{base_name}_{args.suffix}" if args.suffix else base_name

    train_df, val_df, _ = load_and_split_dataset(
        parquet_path,
        feature_cols,
        train_start_year=args.train_start,
        val_year=args.val_year,
    )
    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Empty split for '{parquet_path}' "
            f"(train_rows={len(train_df)}, val_rows={len(val_df)}, val_year={args.val_year})."
        )

    X_tr_raw = np.nan_to_num(
        train_df[feature_cols].to_numpy(dtype=np.float32), nan=0.0
    )
    X_va_raw = np.nan_to_num(
        val_df[feature_cols].to_numpy(dtype=np.float32), nan=0.0
    )

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr_raw)
    X_va_scaled = scaler.transform(X_va_raw)

    clf = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.AdamW,
        optimizer_params={"lr": 1e-2, "weight_decay": 1e-4},
        scheduler_fn=torch.optim.lr_scheduler.CosineAnnealingLR,
        scheduler_params={"T_max": args.max_epochs, "eta_min": 1e-4},
        mask_type="sparsemax",
        device_name=device_name,
        seed=42,
        verbose=5,
    )

    virtual_bs = min(1024, max(256, args.batch_size // 8))

    clf.fit(
        X_train=X_tr_scaled,
        y_train=train_df["Label_Win"].to_numpy(dtype=np.int64),
        eval_set=[(X_va_scaled, val_df["Label_Win"].to_numpy(dtype=np.int64))],
        eval_metric=["logloss"],
        max_epochs=args.max_epochs,
        patience=6,
        batch_size=args.batch_size,
        virtual_batch_size=virtual_bs,
        pin_memory=use_cuda,
        drop_last=False,
    )

    raw_val_probs = clf.predict_proba(X_va_scaled)[:, 1]
    race_val_probs = race_normalize_scores(val_df, raw_val_probs, is_logit=False)
    val_metrics = compute_race_metrics(val_df, race_val_probs)
    oof_df = build_oof_dataframe(val_df, raw_val_probs, race_val_probs)

    gain_map = dict(
        zip(feature_cols, [float(v) for v in clf.feature_importances_])
    )
    split_map = {col: 0 for col in feature_cols}

    # Move all registered and unregistered tensors (group_matrix) to CPU before ONNX trace
    net_cpu = clf.network.eval()
    move_all_tensors_to_cpu(net_cpu)
    replace_sparsemax_for_onnx(net_cpu)
    wrapper = TabNetONNXWrapper(net_cpu, scaler.mean_, scaler.scale_).cpu().eval()

    save_model_artifacts(
        training_dir=training_dir,
        model_name=model_name,
        model_type="tabnet",
        feature_cols=feature_cols,
        importances_gain=gain_map,
        importances_split=split_map,
        val_metrics=val_metrics,
        oof_df=oof_df,
        fitted_model=wrapper,
        sample_input=X_va_raw[:5],
        extra_meta={
            "feature_set": feature_set,
            "train_start": int(args.train_start),
            "val_year": int(args.val_year),
        },
    )


if __name__ == "__main__":
    run_cli_training(
        MODEL_LABEL, train_single_parquet, extra_args_fn=add_tabnet_args
    )