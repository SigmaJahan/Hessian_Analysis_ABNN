"""
Steps:
  1. Baseline: off-diagonal Hessian (word vs sentence) and prediction
     variability under repeated small perturbations.
  2. Perturb word attention, then re-measure both quantities.
  3. Intervention: a few optimizer steps with a reduced learning rate on the
     word-attention parameters, then re-measure both quantities.

Run:
    python scripts/intervention_study.py
"""

import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn

from models.han import HAN
from scripts import data as data_mod
from scripts.diagnostic_tools import (
    ATTENTION_KEYWORDS,
    HessianAnalyzer,
    Perturbator,
)


def prediction_variability(model, loader, layer, alpha, trials, seed):
    """Fraction of test predictions that change relative to the unperturbed
    model, averaged over `trials` independent Gaussian perturbations of `layer`.

    A higher value means the model's outputs are more sensitive (less stable) to
    perturbations in that layer.
    """
    model.eval()
    inputs, _ = next(iter(loader))
    with torch.no_grad():
        base_preds = model(inputs).argmax(dim=1)

    gen = torch.Generator().manual_seed(seed)
    changed_fraction = []
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for _ in range(trials):
        Perturbator.apply_perturbation(model, layer, alpha=alpha, generator=gen)
        with torch.no_grad():
            preds = model(inputs).argmax(dim=1)
        changed = (preds != base_preds).float().mean().item()
        changed_fraction.append(changed)
        model.load_state_dict(state)  # restore before the next trial

    return sum(changed_fraction) / len(changed_fraction)


def off_diagonal(model, loader, criterion, device):
    analyzer = HessianAnalyzer(model, criterion, device=device)
    return analyzer.off_diagonal_block(
        loader,
        ATTENTION_KEYWORDS["HAN"]["Word Attention"],
        ATTENTION_KEYWORDS["HAN"]["Sentence Attention"],
    )


def reduced_lr_intervention(model, loader, criterion, steps, word_lr, base_lr):
    word_kw = ATTENTION_KEYWORDS["HAN"]["Word Attention"]
    word_params, other_params = [], []
    for name, p in model.named_parameters():
        (word_params if any(k in name for k in word_kw) else other_params).append(p)

    optimizer = torch.optim.SGD(
        [
            {"params": word_params, "lr": word_lr},
            {"params": other_params, "lr": base_lr},
        ]
    )
    model.train()
    inputs, targets = next(iter(loader))
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()


def run_intervention(seed, device, alpha, trials):
    print("Running Intervention Study (RQ2 Validation) on HAN...")
    torch.manual_seed(seed)
    loader, n_classes, vocab_size = data_mod.document_loader(seed=seed)
    model = HAN(
        vocab_size=vocab_size, embed_dim=32, hidden_dim=16, num_classes=n_classes
    )
    criterion = nn.CrossEntropyLoss()

    base_off = off_diagonal(model, loader, criterion, device)
    base_var = prediction_variability(
        model, loader, "word_attention", alpha=alpha, trials=trials, seed=seed
    )
    print(
        f"  Baseline:            off-diagonal Hessian = {base_off:+.4f}, "
        f"prediction variability = {base_var * 100:.1f}%"
    )

    # Inject a persistent perturbation into word attention.
    gen = torch.Generator().manual_seed(seed + 1)
    Perturbator.apply_perturbation(model, "word_attention", alpha=alpha, generator=gen)
    pert_off = off_diagonal(model, loader, criterion, device)
    pert_var = prediction_variability(
        model, loader, "word_attention", alpha=alpha, trials=trials, seed=seed
    )
    print(
        f"  After perturbation:  off-diagonal Hessian = {pert_off:+.4f}, "
        f"prediction variability = {pert_var * 100:.1f}%"
    )

    # Targeted intervention: lower learning rate on the coupled word parameters.
    reduced_lr_intervention(
        model, loader, criterion, steps=20, word_lr=1e-3, base_lr=1e-1
    )
    post_off = off_diagonal(model, loader, criterion, device)
    post_var = prediction_variability(
        model, loader, "word_attention", alpha=alpha, trials=trials, seed=seed
    )
    print(
        f"  After intervention:  off-diagonal Hessian = {post_off:+.4f}, "
        f"prediction variability = {post_var * 100:.1f}%"
    )

    improved = abs(post_off) < abs(pert_off) and post_var <= pert_var
    print(
        "\nIntervention "
        + (
            "weakened the coupling and reduced variability."
            if improved
            else "did not improve both metrics on this run; see values above."
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    run_intervention(args.seed, args.device, args.alpha, args.trials)


if __name__ == "__main__":
    main()