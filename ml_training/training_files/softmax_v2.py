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
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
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

MODEL_LABEL = "Listwise Softmax"
MODEL_PREFIX = "softmax"
MAX_RUNNERS = 18


class ListwiseRaceNet(nn.Module):
    """Pointwise MLP with embedded z-score standardization trained via Listwise Softmax CE."""

    def __init__(self, num_features: int, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer(
            "std", torch.tensor(np.where(std == 0, 1.0, std), dtype=torch.float32)
        )
        self.net = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        return self.net(x_norm)


def _build_padded_race_tensors(df, X_raw: np.ndarray):
    """Packs variable-length races into contiguous (N_races, MAX_RUNNERS, F) tensors for batched GPU matmul."""
    y_win = df["Label_Win"].to_numpy()
    race_ids = df["Race_SK"].to_numpy()

    _, start_indices = np.unique(race_ids, return_index=True)
    start_indices = np.sort(start_indices)
    end_indices = np.append(start_indices[1:], len(df))

    num_features = X_raw.shape[1]
    valid_starts, valid_ends, winners = [], [], []

    for start, end in zip(start_indices, end_indices):
        n_runners = end - start
        if n_runners < 2:
            continue
        win_slice = y_win[start:end]
        if win_slice.sum() == 0:
            continue
        winner_idx = int(np.argmax(win_slice))
        if winner_idx < MAX_RUNNERS:
            valid_starts.append(start)
            valid_ends.append(min(end, start + MAX_RUNNERS))
            winners.append(winner_idx)

    n_races = len(valid_starts)
    X_padded = np.zeros((n_races, MAX_RUNNERS, num_features), dtype=np.float32)
    mask = np.zeros((n_races, MAX_RUNNERS), dtype=np.bool_)
    y_target = np.array(winners, dtype=np.int64)

    for i, (s, e) in enumerate(zip(valid_starts, valid_ends)):
        length = e - s
        X_padded[i, :length, :] = X_raw[s:e]
        mask[i, :length] = True

    return (
        torch.from_numpy(X_padded),
        torch.from_numpy(mask),
        torch.from_numpy(y_target),
    )


def add_softmax_args(parser):
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)


def train_single_parquet(parquet_path: str, training_dir: str, args):
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
        print(f"[Softmax] Using GPU (AMP enabled): {torch.cuda.get_device_name(0)}")
    else:
        print("[Softmax] CUDA not available, falling back to CPU.")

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
    scaler.fit(X_tr_raw)

    X_tr_pad, mask_tr, y_tr = _build_padded_race_tensors(train_df, X_tr_raw)
    X_va_pad, mask_va, y_va = _build_padded_race_tensors(val_df, X_va_raw)

    X_tr_pad, mask_tr, y_tr = (
        X_tr_pad.to(device),
        mask_tr.to(device),
        y_tr.to(device),
    )
    X_va_pad, mask_va, y_va = (
        X_va_pad.to(device),
        mask_va.to(device),
        y_va.to(device),
    )

    model = ListwiseRaceNet(
        len(feature_cols), scaler.mean_, scaler.scale_
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2e-3, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    scaler_amp = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = None
    patience = 6
    patience_counter = 0
    n_train_races = X_tr_pad.size(0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train_races, device=device)

        for start in range(0, n_train_races, args.batch_size):
            idx = perm[start : start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                logits = model(X_tr_pad[idx]).squeeze(-1)
                mask_val = -1e4 if logits.dtype == torch.float16 else -1e9
                logits = logits.masked_fill(~mask_tr[idx], mask_val)
                loss = F.cross_entropy(logits, y_tr[idx])

            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                val_logits_pad = model(X_va_pad).squeeze(-1)
                val_mask_val = -1e4 if val_logits_pad.dtype == torch.float16 else -1e9
                val_logits_pad = val_logits_pad.masked_fill(~mask_va, val_mask_val)
                val_loss = float(F.cross_entropy(val_logits_pad, y_va).item())

        if epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | Val Race CE Loss: {val_loss:.4f}"
            )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"Early stopping at epoch {epoch} (best Val CE: {best_val_loss:.4f})"
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model = model.cpu().eval()
    with torch.no_grad():
        raw_val_logits = (
            model(torch.from_numpy(X_va_raw)).squeeze(-1).numpy()
        )

    race_val_probs = race_normalize_scores(val_df, raw_val_logits, is_logit=True)
    val_metrics = compute_race_metrics(val_df, race_val_probs)
    oof_df = build_oof_dataframe(val_df, raw_val_logits, race_val_probs)

    first_linear_weights = (
        model.net[0].weight.detach().abs().sum(dim=0).numpy()
    )
    gain_map = dict(zip(feature_cols, [float(w) for w in first_linear_weights]))
    split_map = {col: 0 for col in feature_cols}

    save_model_artifacts(
        training_dir=training_dir,
        model_name=model_name,
        model_type="listwise_softmax",
        feature_cols=feature_cols,
        importances_gain=gain_map,
        importances_split=split_map,
        val_metrics=val_metrics,
        oof_df=oof_df,
        fitted_model=model,
        sample_input=X_va_raw[:5],
        extra_meta={
            "feature_set": feature_set,
            "train_start": int(args.train_start),
            "val_year": int(args.val_year),
        },
    )


if __name__ == "__main__":
    run_cli_training(
        MODEL_LABEL, train_single_parquet, extra_args_fn=add_softmax_args
    )