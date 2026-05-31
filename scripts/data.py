""" Dataset loaders.

- AG News (HAN, document classification) and SST-2 (DistilBERT, sentiment) load
  through the HuggingFace ``datasets`` library and download on first use.
- HMDB51 (3D-CNN, video classification) is not auto-downloadable under its
  license. Point ``HMDB51_DATA_ROOT`` and ``HMDB51_ANNOTATION_ROOT`` at a local
  copy (see the README). Without them, ``video_loader`` raises
  ``FileNotFoundError`` and callers skip the 3D-CNN rows.

Every loader returns a single-tensor-in interface: ``next(iter(loader))`` yields
``(inputs, targets)`` where ``inputs`` is one tensor and ``targets`` is a class
index tensor. PyHessian and the diagnostic scripts depend on that shape.
"""

import os
import re

import torch
from torch.utils.data import DataLoader, TensorDataset


_AG_NEWS_NUM_SENTENCES = 8
_AG_NEWS_WORDS_PER_SENTENCE = 24

_TOKEN_RE = re.compile(r"[A-Za-z']+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")


def _tokenize_sentences(text):
    sentences = [s for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        sentences = [text]
    return [[w.lower() for w in _TOKEN_RE.findall(s)] for s in sentences]


def _build_vocab(documents, max_size=20000):
    freq = {}
    for doc in documents:
        for sent in doc:
            for w in sent:
                freq[w] = freq.get(w, 0) + 1
    ordered = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    # index 0 = padding, index 1 = unknown
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, _ in ordered[: max_size - 2]:
        vocab[w] = len(vocab)
    return vocab


def _encode_document(doc, vocab, num_sentences, words_per_sentence):
    grid = torch.zeros(num_sentences, words_per_sentence, dtype=torch.long)
    for si, sent in enumerate(doc[:num_sentences]):
        for wi, word in enumerate(sent[:words_per_sentence]):
            grid[si, wi] = vocab.get(word, 1)
    return grid


def document_loader(seed=42, batch_size=4, num_examples=64, split="train"):
    """AG News, encoded for HAN. Returns ``(loader, n_classes, vocab_size)``."""
    from datasets import load_dataset

    torch.manual_seed(seed)
    ds = load_dataset("fancyzhx/ag_news", split=split)
    ds = ds.shuffle(seed=seed).select(range(min(num_examples, len(ds))))

    docs = [_tokenize_sentences(ex["text"]) for ex in ds]
    labels = [int(ex["label"]) for ex in ds]
    vocab = _build_vocab(docs)

    inputs = torch.stack(
        [
            _encode_document(
                doc, vocab, _AG_NEWS_NUM_SENTENCES, _AG_NEWS_WORDS_PER_SENTENCE
            )
            for doc in docs
        ]
    )
    targets = torch.tensor(labels, dtype=torch.long)
    n_classes = int(targets.max().item()) + 1

    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return loader, n_classes, len(vocab)

def sentiment_loader(
    seed=42, batch_size=4, num_examples=32, max_len=64, pretrained="distilbert-base-uncased"
):
    """SST-2, tokenized with the DistilBERT tokenizer.

    Returns ``(loader, n_classes)``. ``inputs`` are token-id tensors of shape
    ``(batch, max_len)``. We pass only ``input_ids`` to keep the single-tensor
    interface PyHessian needs. SST-2 sentences are short, so dropping the
    attention mask (all-ones padding aside) leaves the curvature analysis
    representative.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    ds = load_dataset("stanfordnlp/sst2", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(num_examples, len(ds))))

    enc = tokenizer(
        [ex["sentence"] for ex in ds],
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    inputs = enc["input_ids"]
    targets = torch.tensor([int(ex["label"]) for ex in ds], dtype=torch.long)
    n_classes = int(targets.max().item()) + 1

    dataset = TensorDataset(inputs, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return loader, n_classes


def video_loader(seed=42, batch_size=2, num_examples=8, frames=16, size=112):
    """HMDB51 clips for the 3D-CNN. Returns ``(loader, n_classes)``.

    Requires a local HMDB51 copy via ``HMDB51_DATA_ROOT`` and
    ``HMDB51_ANNOTATION_ROOT``. Raises ``FileNotFoundError`` when they are not
    set so callers can skip the video rows.
    """
    data_root = os.environ.get("HMDB51_DATA_ROOT")
    ann_root = os.environ.get("HMDB51_ANNOTATION_ROOT")
    if not data_root or not ann_root:
        raise FileNotFoundError(
            "HMDB51 not configured. Set HMDB51_DATA_ROOT and "
            "HMDB51_ANNOTATION_ROOT, or run with --skip-video."
        )

    import torchvision
    from torchvision.datasets import HMDB51

    torch.manual_seed(seed)

    def _to_clip(video):
        # torchvision HMDB51 yields (T, H, W, C) uint8 video clips.
        clip = video.float() / 255.0
        clip = clip.permute(3, 0, 1, 2)  # (C, T, H, W)
        clip = torch.nn.functional.interpolate(
            clip.unsqueeze(0),
            size=(frames, size, size),
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)
        return clip

    dataset = HMDB51(
        root=data_root,
        annotation_path=ann_root,
        frames_per_clip=frames,
        step_between_clips=frames,
        fold=1,
        train=True,
        output_format="THWC",
    )

    inputs, targets = [], []
    for i in range(min(num_examples, len(dataset))):
        video, _audio, label = dataset[i]
        inputs.append(_to_clip(video))
        targets.append(int(label))

    inputs = torch.stack(inputs)
    targets = torch.tensor(targets, dtype=torch.long)
    n_classes = len(dataset.classes)

    tensor_ds = TensorDataset(inputs, targets)
    loader = DataLoader(tensor_ds, batch_size=batch_size, shuffle=False)
    return loader, n_classes
