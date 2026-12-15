from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .features import extract_features


class HybridCodeClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, feature_count: int, freeze_encoder: bool = False) -> None:
        super().__init__()
        self.encoder = encoder
        self.encoder_frozen = freeze_encoder
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
        hidden_size = int(encoder.config.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + feature_count, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        if self.encoder_frozen:
            with torch.no_grad():
                output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(torch.cat((pooled, features), dim=1)).squeeze(-1)


class CodeBertPredictor:
    def __init__(
        self,
        model: HybridCodeClassifier,
        tokenizer: Any,
        device: torch.device,
        max_length: int,
        feature_mean: np.ndarray,
        feature_scale: np.ndarray,
        training_metrics: dict[str, Any],
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.feature_mean = feature_mean
        self.feature_scale = feature_scale
        self.training_metrics = training_metrics

    @classmethod
    def load(cls, artifact_dir: Path, device_name: str | None = None) -> "CodeBertPredictor":
        from .features import FEATURE_NAMES

        config_path = artifact_dir / "model_config.json"
        head_path = artifact_dir / "head.safetensors"
        encoder_path = artifact_dir / "encoder"
        if not config_path.is_file() or not head_path.is_file() or not encoder_path.is_dir():
            raise FileNotFoundError(f"Trained model files not found in {artifact_dir}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        encoder = AutoModel.from_pretrained(encoder_path, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
        model = HybridCodeClassifier(encoder, len(FEATURE_NAMES))
        model.head.load_state_dict(load_file(str(head_path), device=str(device)))
        model.to(device)
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=int(config["max_length"]),
            feature_mean=np.asarray(config["feature_mean"], dtype=np.float32),
            feature_scale=np.asarray(config["feature_scale"], dtype=np.float32),
            training_metrics=config.get("test_metrics", {}),
        )

    def predict(self, snippets: list[tuple[str, str]]) -> list[float]:
        if not snippets:
            return []
        codes = [code for code, _ in snippets]
        encoded = self.tokenizer(
            codes,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        raw_features = np.asarray(
            [extract_features(code, language) for code, language in snippets],
            dtype=np.float32,
        )
        normalized = (raw_features - self.feature_mean) / self.feature_scale
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        inputs = {key: value.to(self.device) for key, value in encoded.items()}
        feature_tensor = torch.from_numpy(normalized).to(self.device)
        with torch.inference_mode():
            logits = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                features=feature_tensor,
            )
            probabilities = torch.sigmoid(logits).cpu().tolist()
        return [float(value) for value in probabilities]
