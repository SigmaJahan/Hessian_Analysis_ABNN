"""Thin classification adapter over the from-scratch DistilBERT backbone.

Gives the single-tensor-in, logits-out interface the diagnostic scripts and
PyHessian use: ``model(input_ids) -> logits``. The backbone keeps the official
module names, so ``q_lin``/``k_lin``/``v_lin``/``out_lin`` remain isolable.
"""

import torch.nn as nn

from models.distilbert import DistilBertModel


class DistilBertClassifier(nn.Module):
    def __init__(self, num_classes, pretrained="distilbert-base-uncased"):
        super().__init__()
        if pretrained:
            self.distilbert = DistilBertModel.from_pretrained(pretrained)
        else:
            self.distilbert = DistilBertModel()
        dim = self.distilbert.config.dim
        # The standard DistilBERT sequence-classification head.
        self.pre_classifier = nn.Linear(dim, dim)
        self.classifier = nn.Linear(dim, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, input_ids, attention_mask=None):
        hidden = self.distilbert(input_ids, attention_mask)
        pooled = hidden[:, 0]  # [CLS] token representation
        pooled = nn.functional.relu(self.pre_classifier(pooled))
        pooled = self.dropout(pooled)
        return self.classifier(pooled)
