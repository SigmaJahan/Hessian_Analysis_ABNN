"""DistilBERT implemented from scratch.

The module names match the official HuggingFace ``distilbert-base-uncased``
layout (``distilbert.embeddings.word_embeddings``,
``distilbert.transformer.layer.{i}.attention.{q,k,v,out}_lin``, and so on), so
the official pretrained weights load into it by name through ``from_pretrained``.
The forward pass mirrors the official implementation, so the logits match the
HuggingFace model on the same weights (see ``models/_check_distilbert.py``).

The attention submodule names ``q_lin``, ``k_lin``, ``v_lin``, ``out_lin`` are
the keywords the diagnostic scripts isolate for RQ1/RQ2.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistilBertConfig:
    """The ``distilbert-base-uncased`` hyperparameters."""

    def __init__(
        self,
        vocab_size=30522,
        max_position_embeddings=512,
        dim=768,
        n_layers=6,
        n_heads=12,
        hidden_dim=3072,
        dropout=0.1,
        attention_dropout=0.1,
        pad_token_id=0,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.pad_token_id = pad_token_id


class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.dim, padding_idx=config.pad_token_id
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.dim
        )
        self.LayerNorm = nn.LayerNorm(config.dim, eps=1e-12)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1)),
            persistent=False,
        )

    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        position_ids = self.position_ids[:, :seq_len]
        embeddings = self.word_embeddings(input_ids) + self.position_embeddings(
            position_ids
        )
        embeddings = self.LayerNorm(embeddings)
        return self.dropout(embeddings)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.dim = config.dim
        self.dropout = nn.Dropout(config.attention_dropout)
        # The four projections the diagnostics isolate.
        self.q_lin = nn.Linear(config.dim, config.dim)
        self.k_lin = nn.Linear(config.dim, config.dim)
        self.v_lin = nn.Linear(config.dim, config.dim)
        self.out_lin = nn.Linear(config.dim, config.dim)

    def forward(self, x, mask):
        bs, seq_len, dim = x.shape
        head_dim = dim // self.n_heads

        def shape(t):
            return t.view(bs, -1, self.n_heads, head_dim).transpose(1, 2)

        def unshape(t):
            return t.transpose(1, 2).contiguous().view(bs, -1, self.n_heads * head_dim)

        q = shape(self.q_lin(x))
        k = shape(self.k_lin(x))
        v = shape(self.v_lin(x))

        q = q / math.sqrt(head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1))  # (bs, heads, seq, seq)

        if mask is not None:
            mask_expanded = (mask == 0).view(bs, 1, 1, seq_len)
            scores = scores.masked_fill(mask_expanded, float("-inf"))

        weights = self.dropout(F.softmax(scores, dim=-1))
        context = unshape(torch.matmul(weights, v))
        return self.out_lin(context)


class FFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.lin1 = nn.Linear(config.dim, config.hidden_dim)
        self.lin2 = nn.Linear(config.hidden_dim, config.dim)

    def forward(self, x):
        return self.dropout(self.lin2(F.gelu(self.lin1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadSelfAttention(config)
        self.sa_layer_norm = nn.LayerNorm(config.dim, eps=1e-12)
        self.ffn = FFN(config)
        self.output_layer_norm = nn.LayerNorm(config.dim, eps=1e-12)

    def forward(self, x, mask):
        sa = self.attention(x, mask)
        x = self.sa_layer_norm(sa + x)
        ff = self.ffn(x)
        x = self.output_layer_norm(ff + x)
        return x


class Transformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

    def forward(self, x, mask):
        for block in self.layer:
            x = block(x, mask)
        return x


class DistilBertModel(nn.Module):
    """Backbone with the official module layout."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or DistilBertConfig()
        self.embeddings = Embeddings(self.config)
        self.transformer = Transformer(self.config)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()
        x = self.embeddings(input_ids)
        return self.transformer(x, attention_mask)

    @classmethod
    def from_pretrained(cls, name="distilbert-base-uncased"):
        """Load the official pretrained weights into this from-scratch model.

        The state-dict keys of the official model are prefixed with
        ``distilbert.``. We strip that prefix and load by name. Loading is
        strict, so a name mismatch fails loudly rather than silently leaving
        weights at their random initialization.
        """
        from transformers import DistilBertModel as HFDistilBertModel

        hf = HFDistilBertModel.from_pretrained(name)
        cfg = hf.config
        config = DistilBertConfig(
            vocab_size=cfg.vocab_size,
            max_position_embeddings=cfg.max_position_embeddings,
            dim=cfg.dim,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            attention_dropout=cfg.attention_dropout,
            pad_token_id=cfg.pad_token_id,
        )
        model = cls(config)

        hf_state = hf.state_dict()
        remapped = {}
        for k, v in hf_state.items():
            key = k[len("distilbert.") :] if k.startswith("distilbert.") else k
            remapped[key] = v
        # position_ids is a non-persistent buffer here; drop it if present.
        remapped.pop("embeddings.position_ids", None)
        model.load_state_dict(remapped, strict=True)
        return model
