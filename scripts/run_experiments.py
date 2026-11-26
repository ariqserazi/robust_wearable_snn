import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.esn_baseline import LeakyESNClassifier
from src.baselines.feature_baseline import WindowFeatureClassifier
from src.data.corruption import (
    apply_corruption_mask,
    generate_channel_loss_masks,
    generate_intermittent_gap_masks,
)
from src.data.dataset import build_har_splits
from src.evaluation.metrics import compute_classification_metrics
from src.spiking.lif_reservoir import SpikingLIFReservoir
from src.spiking.readout import SpikingReservoirClassifier


def build_tuning_config_snapshot(cfg):
    return {
        "data": {
            "include_total_acc": cfg["data"]["include_total_acc"],
            "dt_ms": cfg["data"]["dt_ms"],
            "val_participant_count": cfg["data"]["val_participant_count"],
        },
        "reservoir": {
            k: v for k, v in cfg["reservoir"].items() if k != "pilot_sizes"
        },
        "tuning": cfg["tuning"],
    }


def evaluate_condition_set(clf, X_dict, y_true, activity_names, is_spiking=False):
    metrics_by_key = {}
    for key, X_eval in X_dict.items():
        if is_spiking:
            preds, r_out, eval_sec = clf.predict_and_measure(X_eval)
            m = compute_classification_metrics(y_true, preds, activity_names)
            m.update(
                {
                    "eval_time_sec": eval_sec,
                    "mean_spikes_per_window": r_out.mean_spikes_per_window,
                    "mean_firing_rate_hz": r_out.mean_firing_rate_hz,
                    "mean_synops_per_window": r_out.mean_synops_per_window,
                }
            )
        else:
            preds, eval_sec = clf.predict_and_measure(X_eval)
            m = compute_classification_metrics(y_true, preds, activity_names)
            m["eval_time_sec"] = eval_sec
        metrics_by_key[key] = m
    return metrics_by_key


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    splits = build_har_splits(
        raw_dir=ROOT / cfg["data"]["raw_dir"],
        include_total_acc=cfg["data"]["include_total_acc"],
        val_participant_count=cfg["data"]["val_participant_count"],
    )
    res_cfg = cfg["reservoir"]
    seeds = cfg["seeds"]
    fracs = cfg["corruption"]["intermittent_fractions"]

    tuning_path = ROOT / "results" / "tuning_results.json"
    expected_snapshot = build_tuning_config_snapshot(cfg)
    if tuning_path.exists():
        with open(tuning_path) as f:
            tuned = json.load(f)
        if tuned.get("config_snapshot") != expected_snapshot:
            raise ValueError(
                "Saved results/tuning_results.json does not match configs/config.yaml; "
                "re-run scripts/tune_hyperparams.py before running experiments."
            )
        hom_tau = tuned["selected_homogeneous"]["tau_ms"]
        hom_alpha = tuned["selected_homogeneous"]["readout_alpha"]
        het_tau = tuned["selected_heterogeneous"]["tau_triplet_ms"]
        het_alpha = tuned["selected_heterogeneous"]["readout_alpha"]
    else:
        hom_tau, hom_alpha = 80.0, 5.0
        het_tau, het_alpha = [40.0, 160.0, 640.0], 5.0

    n_test, window_len, n_channels = splits.X_test.shape
    intermittent_masks = generate_intermittent_gap_masks(
        n_windows=n_test,
        window_length=window_len,
        n_channels=n_channels,
        missing_fractions=fracs,
        seed=cfg["corruption"]["mask_seed"],
    )
    channel_masks = generate_channel_loss_masks(
        n_windows=n_test,
        window_length=window_len,
        channel_names=splits.channel_names,
    )

    X_test_intermittent = {
        f"{f:.2f}": apply_corruption_mask(splits.X_test, intermittent_masks[round(f, 2)])
        for f in fracs
    }
    X_test_channel = {
        ch: apply_corruption_mask(splits.X_test, channel_masks[ch])
        for ch in splits.channel_names
    }

    results = {
        "seeds": seeds,
        "intermittent_fractions": [f"{f:.2f}" for f in fracs],
        "channel_names": splits.channel_names,
        "activity_names": splits.activity_names,
        "selected_hyperparameters": {
            "homogeneous_tau_ms": hom_tau,
            "homogeneous_readout_alpha": hom_alpha,
            "heterogeneous_tau_triplet_ms": het_tau,
            "heterogeneous_readout_alpha": het_alpha,
        },
        "models": {
            "Heterogeneous LIF": {"seeds": []},
            "Homogeneous LIF": {"seeds": []},
            "Non-Spiking ESN": {"seeds": []},
            "Feature Classifier": {"seeds": []},
        },
    }

    common_res_kwargs = {
        "n_inputs": n_channels,
        "n_neurons": res_cfg["n_neurons"],
        "dt_ms": cfg["data"]["dt_ms"],
        "p_rec": res_cfg["p_rec"],
        "excitatory_fraction": res_cfg["excitatory_fraction"],
        "spectral_radius": res_cfg["spectral_radius"],
        "input_scale": res_cfg["input_scale"],
        "v_th": res_cfg["v_th"],
        "bias_current": res_cfg["bias_current"],
        "n_temporal_bins": res_cfg["n_temporal_bins"],
    }

    for seed in seeds:
        print(f"\n--- Running Seed {seed} ---")

        res_het = SpikingLIFReservoir(
            tau_mode="heterogeneous",
            tau_values_ms=het_tau,
            seed=seed,
            **common_res_kwargs,
        )
        clf_het = SpikingReservoirClassifier(res_het, readout_alpha=het_alpha).fit(
            splits.X_train_full, splits.y_train_full
        )

        res_hom = SpikingLIFReservoir(
            tau_mode="homogeneous",
            tau_values_ms=hom_tau,
            seed=seed,
            **common_res_kwargs,
        )
        clf_hom = SpikingReservoirClassifier(res_hom, readout_alpha=hom_alpha).fit(
            splits.X_train_full, splits.y_train_full
        )

        clf_esn = LeakyESNClassifier(
            n_inputs=n_channels,
            n_neurons=res_cfg["n_neurons"],
            tau_ms=hom_tau,
            dt_ms=cfg["data"]["dt_ms"],
            p_rec=res_cfg["p_rec"],
            spectral_radius=res_cfg["spectral_radius"],
            input_scale=res_cfg["input_scale"],
            n_temporal_bins=res_cfg["n_temporal_bins"],
            readout_alpha=hom_alpha,
            seed=seed,
        ).fit(splits.X_train_full, splits.y_train_full)

        clf_feat = WindowFeatureClassifier(alpha=10.0, seed=seed).fit(
            splits.X_train_full, splits.y_train_full
        )

        model_roster = [
            ("Heterogeneous LIF", clf_het, True),
            ("Homogeneous LIF", clf_hom, True),
            ("Non-Spiking ESN", clf_esn, False),
            ("Feature Classifier", clf_feat, False),
        ]

        for model_name, model_obj, is_spk in model_roster:
            seed_entry = {
                "seed": seed,
                "train_time_sec": model_obj.train_time_sec,
                "model_size_bytes": model_obj.model_size_bytes,
                "intermittent": evaluate_condition_set(
                    model_obj, X_test_intermittent, splits.y_test, splits.activity_names, is_spiking=is_spk
                ),
                "channel_loss": evaluate_condition_set(
                    model_obj, X_test_channel, splits.y_test, splits.activity_names, is_spiking=is_spk
                ),
            }
            results["models"][model_name]["seeds"].append(seed_entry)
            print(
                f"  {model_name:18s} | "
                f"clean: {seed_entry['intermittent']['0.00']['macro_f1']:.4f} | "
                f"20% gap: {seed_entry['intermittent']['0.20']['macro_f1']:.4f} | "
                f"30% gap: {seed_entry['intermittent']['0.30']['macro_f1']:.4f}"
            )

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
