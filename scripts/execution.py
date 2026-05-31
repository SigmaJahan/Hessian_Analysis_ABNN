"""
The 3D-CNN row set is skipped automatically if HMDB51 is not available locally
(see scripts/data.py and the README for the one-time HMDB51 download).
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
from scripts.diagnostic_tools import (
    ATTENTION_KEYWORDS,
    GradientAnalyzer,
    HessianAnalyzer,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def _set_seed(seed):
    torch.manual_seed(seed)


def _status(trace):
    """Stable (positive-trace) vs Fragile (negative-trace) per the paper's
    curvature reading."""
    return "Fragile" if trace < 0 else "Stable"


def warmup_train(model, loader, epochs, lr):
    if epochs <= 0:
        return model
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
    return model


def build_han(seed, epochs):
    _set_seed(seed)
    loader, n_classes, vocab_size = data_mod.document_loader(seed=seed)
    model = HAN(
        vocab_size=vocab_size, embed_dim=32, hidden_dim=16, num_classes=n_classes
    )
    warmup_train(model, loader, epochs, lr=1e-2)
    return model, loader


def build_cnn3d(seed, epochs):
    _set_seed(seed)
    loader, n_classes = data_mod.video_loader(seed=seed)
    model = CNN3D(num_classes=n_classes)
    warmup_train(model, loader, epochs, lr=1e-3)
    return model, loader


def build_distilbert(seed, epochs):
    _set_seed(seed)
    loader, n_classes = data_mod.sentiment_loader(seed=seed)
    model = DistilBertClassifier(num_classes=n_classes, pretrained="distilbert-base-uncased")
    warmup_train(model, loader, epochs, lr=2e-5)
    return model, loader


def run_curvature_analysis(device, seed, skip_video, epochs):
    print("Running Curvature Analysis (RQ1)...")
    criterion = nn.CrossEntropyLoss()
    rows = []
    grad_rows = []

    builders = [("HAN", build_han), ("DistilBERT", build_distilbert)]
    if not skip_video:
        builders.insert(1, ("3D-CNN", build_cnn3d))

    for model_name, builder in builders:
        try:
            model, loader = builder(seed, epochs)
        except (FileNotFoundError, ImportError) as exc:
            print(f"  [skip] {model_name}: {exc}")
            continue

        analyzer = HessianAnalyzer(model, criterion, device=device)
        grad_analyzer = GradientAnalyzer(model, criterion, device=device)
        layer_keywords = ATTENTION_KEYWORDS[model_name]

        # First-order gradient baseline (one backward pass over the whole model).
        grad_norms = grad_analyzer.layer_grad_norms(loader, layer_keywords)

        for layer_label, keywords in layer_keywords.items():
            try:
                metrics = analyzer.layer_metrics(loader, keywords)
            except ValueError as exc:
                print(f"  [skip] {model_name}/{layer_label}: {exc}")
                continue
            trace = metrics["trace"]
            eig = metrics["top_eigenvalues"]
            rows.append(
                {
                    "Model": model_name,
                    "Layer": layer_label,
                    "H.Trace": round(trace, 4),
                    "Top Eigenvalues": ", ".join(f"{v:.4f}" for v in eig),
                    "Status": _status(trace),
                }
            )
            grad_rows.append(
                {
                    "Model": model_name,
                    "Layer": layer_label,
                    "Grad Norm": round(grad_norms.get(layer_label, 0.0), 4),
                }
            )
            print(
                f"  {model_name:>10} | {layer_label:<18} "
                f"trace={trace:+.4f}  eig={eig}  ({_status(trace)})"
            )

    df = pd.DataFrame(rows)
    print("\nCurvature Analysis Results (computed)")
    print(df.to_string(index=False) if not df.empty else "  (no rows)")
    df.to_csv(os.path.join(RESULTS_DIR, "curvature_analysis.csv"), index=False)

    grad_df = pd.DataFrame(grad_rows)
    grad_df.to_csv(os.path.join(RESULTS_DIR, "gradient_baseline.csv"), index=False)
    return df


def run_interaction_analysis(device, seed, epochs):
    print("\nRunning Parameter Interaction Analysis (RQ2)...")
    criterion = nn.CrossEntropyLoss()
    model, loader = build_han(seed, epochs)
    analyzer = HessianAnalyzer(model, criterion, device=device)

    word_kw = ATTENTION_KEYWORDS["HAN"]["Word Attention"]
    sent_kw = ATTENTION_KEYWORDS["HAN"]["Sentence Attention"]

    interactions = {
        ("Word Attention", "Sentence Attention"): analyzer.off_diagonal_block(
            loader, word_kw, sent_kw
        ),
        ("Word Attention", "Word Attention"): analyzer.off_diagonal_block(
            loader, word_kw, word_kw
        ),
        ("Sentence Attention", "Sentence Attention"): analyzer.off_diagonal_block(
            loader, sent_kw, sent_kw
        ),
    }

    rows = [
        {"Group A": a, "Group B": b, "Off-Diagonal Hessian (mean)": round(v, 4)}
        for (a, b), v in interactions.items()
    ]
    df = pd.DataFrame(rows)
    print("\nHAN Off-Diagonal Hessian Interactions (computed)")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(RESULTS_DIR, "interaction_analysis.csv"), index=False)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip 3D-CNN/HMDB51 (use when the video data is not downloaded).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Warm-up training epochs before analysis so curvature is measured "
        "on a trained loss surface (the paper's setting). Use 0 to analyze the "
        "model as initialized.",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    run_curvature_analysis(args.device, args.seed, args.skip_video, args.epochs)
    run_interaction_analysis(args.device, args.seed, args.epochs)


if __name__ == "__main__":
    main()