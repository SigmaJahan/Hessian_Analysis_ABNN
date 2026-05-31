""" DistilBERT must produce the same
hidden states as the official HuggingFace model on the same pretrained weights.

Run:
    python models/_check_distilbert.py

Requires network access on first run to download distilbert-base-uncased.
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from models.distilbert import DistilBertModel


def main():
    from transformers import AutoTokenizer
    from transformers import DistilBertModel as HFDistilBertModel

    name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(name)
    enc = tokenizer(
        ["the movie was great", "a dull and lifeless film"],
        padding=True,
        return_tensors="pt",
    )

    ours = DistilBertModel.from_pretrained(name).eval()
    theirs = HFDistilBertModel.from_pretrained(name).eval()

    with torch.no_grad():
        out_ours = ours(enc["input_ids"], enc["attention_mask"])
        out_theirs = theirs(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
        ).last_hidden_state

    max_diff = (out_ours - out_theirs).abs().max().item()
    print(f"max abs difference in hidden states: {max_diff:.3e}")
    assert max_diff < 1e-4, "from-scratch DistilBERT diverges from HuggingFace"
    print("PASS: from-scratch DistilBERT matches HuggingFace.")


if __name__ == "__main__":
    main()
