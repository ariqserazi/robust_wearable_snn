import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.corruption import generate_channel_loss_masks, generate_intermittent_gap_masks
from src.data.dataset import build_har_splits


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    raw_dir = ROOT / cfg["data"]["raw_dir"]
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    proc_dir.mkdir(parents=True, exist_ok=True)

    splits = build_har_splits(
        raw_dir=raw_dir,
        include_total_acc=cfg["data"]["include_total_acc"],
        val_participant_count=cfg["data"]["val_participant_count"],
        split_seed=119582,
    )

    n_test, window_len, n_channels = splits.X_test.shape

    intermittent_masks = generate_intermittent_gap_masks(
        n_windows=n_test,
        window_length=window_len,
        n_channels=n_channels,
        missing_fractions=cfg["corruption"]["intermittent_fractions"],
        seed=cfg["corruption"]["mask_seed"],
    )
    channel_masks = generate_channel_loss_masks(
        n_windows=n_test,
        window_length=window_len,
        channel_names=splits.channel_names,
    )

    # Save pre-split standardized arrays
    np.savez_compressed(
        proc_dir / "uci_har_splits.npz",
        X_train_full=splits.X_train_full,
        y_train_full=splits.y_train_full,
        subj_train_full=splits.subj_train_full,
        X_fit=splits.X_fit,
        y_fit=splits.y_fit,
        subj_fit=splits.subj_fit,
        X_val=splits.X_val,
        y_val=splits.y_val,
        subj_val=splits.subj_val,
        X_test=splits.X_test,
        y_test=splits.y_test,
        subj_test=splits.subj_test,
        scaler_mean=splits.scaler_mean,
        scaler_std=splits.scaler_std,
    )

    # Save evaluation corruption masks
    np.savez_compressed(
        proc_dir / "corruption_masks.npz",
        **{f"intermittent_{k:.2f}": v for k, v in intermittent_masks.items()},
        **{f"channel_{k}": v for k, v in channel_masks.items()},
    )

    metadata = {
        "n_train_windows": int(splits.X_train_full.shape[0]),
        "n_fit_windows": int(splits.X_fit.shape[0]),
        "n_val_windows": int(splits.X_val.shape[0]),
        "n_test_windows": int(splits.X_test.shape[0]),
        "window_length": int(window_len),
        "n_channels": int(n_channels),
        "channel_names": splits.channel_names,
        "activity_names": splits.activity_names,
        "fit_participants": [int(x) for x in np.unique(splits.subj_fit)],
        "val_participants": [int(x) for x in np.unique(splits.subj_val)],
        "test_participants": [int(x) for x in np.unique(splits.subj_test)],
    }
    with open(proc_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("UCI HAR data preparation complete:")
    print(f"  Train (full): {splits.X_train_full.shape}")
    print(f"  Fit split:    {splits.X_fit.shape}")
    print(f"  Val split:    {splits.X_val.shape}")
    print(f"  Test split:   {splits.X_test.shape}")


if __name__ == "__main__":
    main()
