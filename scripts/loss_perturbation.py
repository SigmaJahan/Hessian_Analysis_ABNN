"""Loss sensitivity to parameter perturbations.
Run:
    python scripts/loss_perturbation.py --model HAN
"""

import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import torch
import torch.nn as nn

from models.cnn3d import CNN3D
from models.distilbert_wrapper import DistilBertClassifier
from models.han import HAN
from scripts import data as data_mod
from scripts.diagnostic_tools import ATTENTION_KEYWORDS, Perturbator

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def build(model_name, seed):
    torch.manual_seed(seed)
    if model_name == "HAN":
        loader, n_classes, vocab_size = data_mod.document_loader(seed=seed)
        model = HAN(vocab_size=vocab_size, embed_dim=32, hidden_dim=16, num_classes=n_classes)
    elif model_name == "3D-CNN":
        loader, n_classes = data_mod.video_loader(seed=seed)
        model = CNN3D(num_classes=n_classes)
    elif model_name == "DistilBERT":
        loader, n_classes = data_mod.sentiment_loader(seed=seed)
        model = DistilBertClassifier(num_classes=n_classes, pretrained="distilbert-base-uncased")
    else:
        raise ValueError(f"Unknown model {model_name}")
    return model, loader


def sweep(model, loader, layer_keywords, alphas, draws, seed):
    """Return a dict layer_label -> list of mean losses, one per alpha."""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    inputs, targets = next(iter(loader))
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator().manual_seed(seed)

    curves = {}
    for label, keywords in layer_keywords.items():
        keyword = keywords[0]
        losses = []
        for alpha in alphas:
            draw_losses = []
            for _ in range(draws):
                for kw in keywords:
                    Perturbator.apply_perturbation(model, kw, alpha=alpha, generator=gen)
                with torch.no_grad():
                    draw_losses.append(criterion(model(inputs), targets).item())
                model.load_state_dict(state)
            losses.append(sum(draw_losses) / len(draw_losses))
        curves[label] = losses
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HAN", choices=["HAN", "3D-CNN", "DistilBERT"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--max-alpha", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=11)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    try:
        model, loader = build(args.model, args.seed)
    except (FileNotFoundError, ImportError) as exc:
        print(f"[skip] {args.model}: {exc}")
        return

    alphas = [args.max_alpha * i / (args.steps - 1) for i in range(args.steps)]
    curves = sweep(model, loader, ATTENTION_KEYWORDS[args.model], alphas, args.draws, args.seed)

    df = pd.DataFrame({"alpha": alphas, **curves})
    out_csv = os.path.join(RESULTS_DIR, f"loss_perturbation_{args.model}.csv")
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved {out_csv}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for label, losses in curves.items():
            plt.plot(alphas, losses, marker="o", label=label)
        plt.xlabel(r"perturbation magnitude $\alpha$")
        plt.ylabel("loss")
        plt.title(f"Loss sensitivity to perturbations ({args.model})")
        plt.legend()
        out_png = os.path.join(RESULTS_DIR, f"loss_perturbation_{args.model}.png")
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"Saved {out_png}")
    except ImportError:
        print("matplotlib not installed; skipped the plot.")


if __name__ == "__main__":
    main()