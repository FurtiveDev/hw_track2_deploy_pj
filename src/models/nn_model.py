# -*- coding: utf-8 -*-
"""Нейросетевая модель кредитного скоринга (PyTorch MLP) для экспорта в ONNX."""

import torch
import torch.nn as nn


class CreditScoringNN(nn.Module):
    """Табличный MLP для бинарной классификации вероятности дефолта (PD).

    Возвращает логиты; для вероятностей используйте predict_proba или sigmoid.
    """

    def __init__(self, in_features: int, hidden_dims=(128, 64, 32), dropout: float = 0.2):
        super().__init__()
        self.in_features = in_features
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self.forward(x))
