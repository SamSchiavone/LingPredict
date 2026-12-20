from pathlib import Path

PRED_DIR = Path("results/predictions")

def save_predictions(df, p, model, split):
    """Write per-token predicted probabilities for one model and split."""
    assert len(df) == len(p), f"{model}/{split}: {len(df)} rows but {len(p)} predictions"
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out = df[["user", "token_id", "token", "token_wrong"]].copy()
    out["p"] = p
    out.to_parquet(PRED_DIR / f"{model}_{split}.parquet", index=False)
