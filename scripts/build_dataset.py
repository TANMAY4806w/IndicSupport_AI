"""CLI script to generate the Phase 1 multilingual ticket dataset and splits."""

from __future__ import annotations

import argparse
import pandas as pd

from indicsupport.config import load_phase1_config
from indicsupport.data import generate_and_save_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IndicSupport AI Phase 1 dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to phase1.yaml")
    args = parser.parse_args()

    cfg = load_phase1_config(args.config)
    paths = generate_and_save_dataset(
        output_dir=cfg.output_dir,
        total_samples=cfg.total_samples,
        language_weights=cfg.language_weights,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
        use_public_seed=True,
        public_seed_samples=600,
    )

    full_df = pd.read_csv(paths["full"])
    print(f"Saved dataset to {cfg.output_dir} ({len(full_df)} total rows)")
    print("\nSource distribution:\n", full_df["source"].value_counts().to_string())
    print("\nLanguage distribution:\n", full_df["language"].value_counts().to_string())
    print("\nIntent distribution:\n", full_df["intent"].value_counts().to_string())
    print("\nUrgency distribution:\n", full_df["urgency"].value_counts().to_string())
    for split_name in ("train", "val", "test"):
        split_df = pd.read_csv(paths[split_name])
        print(f"  {split_name}: {len(split_df)} rows -> {paths[split_name]}")


if __name__ == "__main__":
    main()
