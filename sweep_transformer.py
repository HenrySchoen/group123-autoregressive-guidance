import argparse
import csv
import json
import math
from pathlib import Path

import torch
import wandb

from load_data import get_loaders
from protgen.models.transformer import Transformer
from train import evaluate, get_device, train_epoch

BASELINE = {"n_layers": 4, "d_model": 128, "n_heads": 4, "dropout": 0.1, "lr": 3e-4}
CONFIGS = {
    "baseline": {},
    "layers2": {"n_layers": 2},
    "layers6": {"n_layers": 6},
    "width64": {"d_model": 64},
    "width256": {"d_model": 256},
    "dropout0.2": {"dropout": 0.2},
    "lr1e-3": {"lr": 1e-3},
}

BASELINE2 = {"n_layers": 6, "d_model": 256, "n_heads": 4, "dropout": 0.1, "lr": 1e-3}
CONFIGS2 = {
    "l6_w256": {},
    "l6_w256_lr5e-4": {"lr": 5e-4},
    "l6_w256_d0.2": {"dropout": 0.2},
    "l8_w128": {"n_layers": 8, "d_model": 128},
    "l6_w512_lr5e-4": {"d_model": 512, "n_heads": 8, "lr": 5e-4},
}


def run(name, cfg, args, device, out_dir):
    torch.manual_seed(args.seed)
    loaders = get_loaders(args.batch_size)
    train_loader, val_loader = loaders[3], loaders[4]

    model = Transformer(d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                        n_heads=cfg["n_heads"], dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)

    if args.wandb:
        wandb.init(entity="leonard-sima", project="autoaggressive-guidance",
                   group="transformer-sweep", name=name, config={**cfg, "seed": args.seed})

    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[{name}] epoch {epoch}/{args.epochs} train {train_loss:.4f} val {val_loss:.4f}", flush=True)
        if args.wandb:
            wandb.log({"train_loss": train_loss, "val_loss": val_loss,
                       "val_ppl": math.exp(val_loss), "epoch": epoch})
    if args.wandb:
        wandb.finish()

    (out_dir / f"{name}_history.json").write_text(json.dumps(history, indent=1))
    best = min(history, key=lambda h: h["val_loss"])
    return {
        "name": name,
        **cfg,
        "params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best["epoch"],
        "best_val_loss": round(best["val_loss"], 4),
        "best_val_ppl": round(math.exp(best["val_loss"]), 3),
        "final_train_loss": round(history[-1]["train_loss"], 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--round", type=int, choices=[1, 2], default=1)
    parser.add_argument("--only", nargs="*", help="only run these config names")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    if args.round == 1:
        base, configs, out_dir = BASELINE, CONFIGS, Path("results/sweep")
    else:
        base, configs, out_dir = BASELINE2, CONFIGS2, Path("results/sweep_round2")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    rows = []
    for name in args.only or configs:
        cfg = {**base, **configs[name]}
        print(f"== {name}: {cfg}", flush=True)
        rows.append(run(name, cfg, args, device, out_dir))

        with open(out_dir / "sweep.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print("\nname             params  best_ep  val_loss  val_ppl  train_loss")
    for r in sorted(rows, key=lambda r: r["best_val_loss"]):
        print(f"{r['name']:<16} {r['params']:>7} {r['best_epoch']:>8} {r['best_val_loss']:>9} "
              f"{r['best_val_ppl']:>8} {r['final_train_loss']:>11}")


if __name__ == "__main__":
    main()
