from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from backend.app.features import FEATURE_NAMES, extract_features
from backend.app.model import HybridCodeClassifier


BACKEND_ROOT = Path(__file__).resolve().parent
DATA_DIR = BACKEND_ROOT / "data" / "raw"
DEFAULT_OUTPUT = BACKEND_ROOT / "artifacts" / "codebert-hybrid"
MODEL_NAME = "microsoft/codebert-base"


def load_split(path: Path) -> tuple[list[dict[str, Any]], Counter[int]]:
    records: list[dict[str, Any]] = []
    labels: Counter[int] = Counter()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                row = json.loads(line)
                code = row["func"]
                label = int(row["target"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid dataset row: {error}") from error
            if not isinstance(code, str) or not code.strip() or label not in (0, 1):
                raise ValueError(f"{path}:{line_number}: expected non-empty func and a binary target")
            records.append({"code": code, "target": label, "idx": row.get("idx")})
            labels[label] += 1
    if not records:
        raise ValueError(f"Dataset split is empty: {path}")
    return records, labels


def encode_split(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    language: str = "c",
) -> tuple[TensorDataset, np.ndarray]:
    all_ids: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_features: list[list[float]] = []
    all_labels: list[int] = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        encoded = tokenizer(
            [row["code"] for row in batch],
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        all_ids.append(encoded["input_ids"])
        all_masks.append(encoded["attention_mask"])
        all_features.extend(extract_features(row["code"], language) for row in batch)
        all_labels.extend(row["target"] for row in batch)
        if start and start % (batch_size * 100) == 0:
            print(f"  encoded {start:,}/{len(records):,}", flush=True)

    features = np.asarray(all_features, dtype=np.float32)
    dataset = TensorDataset(
        torch.cat(all_ids),
        torch.cat(all_masks),
        torch.from_numpy(features),
        torch.tensor(all_labels, dtype=torch.float32),
    )
    return dataset, features


def evaluate(
    model: HybridCodeClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    with torch.inference_mode():
        for input_ids, mask, features, target in loader:
            logits = model(input_ids.to(device), mask.to(device), features.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().tolist())
            labels.extend(target.to(torch.int64).tolist())
    predicted = np.asarray(probabilities)
    truth = np.asarray(labels)
    binary = predicted >= 0.5
    metrics = {
        "precision": float(precision_score(truth, binary, zero_division=0)),
        "recall": float(recall_score(truth, binary, zero_division=0)),
        "f1": float(f1_score(truth, binary, zero_division=0)),
        "pr_auc": float(average_precision_score(truth, predicted)),
        "roc_auc": float(roc_auc_score(truth, predicted)),
    }
    return metrics, predicted


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_records, train_counts = load_split(DATA_DIR / "train.jsonl")
    valid_records, valid_counts = load_split(DATA_DIR / "valid.jsonl")
    test_records, test_counts = load_split(DATA_DIR / "test.jsonl")
    print(f"train rows={len(train_records):,} labels={dict(train_counts)}")
    print(f"valid rows={len(valid_records):,} labels={dict(valid_counts)}")
    print(f"test rows={len(test_records):,} labels={dict(test_counts)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_data, train_features = encode_split(train_records, tokenizer, args.max_length, args.tokenize_batch_size)
    valid_data, _ = encode_split(valid_records, tokenizer, args.max_length, args.tokenize_batch_size)
    test_data, _ = encode_split(test_records, tokenizer, args.max_length, args.tokenize_batch_size)

    feature_mean = train_features.mean(axis=0)
    feature_scale = train_features.std(axis=0)
    feature_scale[feature_scale < 1e-6] = 1.0
    for dataset in (train_data, valid_data, test_data):
        normalized = (dataset.tensors[2].numpy() - feature_mean) / feature_scale
        dataset.tensors = (*dataset.tensors[:2], torch.from_numpy(normalized.astype(np.float32)), *dataset.tensors[3:])

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device={device} max_length={args.max_length} batch_size={args.batch_size}")
    encoder = AutoModel.from_pretrained(args.model_name)
    model = HybridCodeClassifier(encoder, len(FEATURE_NAMES), freeze_encoder=not args.unfreeze_encoder).to(device)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_data, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)

    positives = train_counts[1]
    negatives = train_counts[0]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives], device=device))
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=0.01,
    )
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        if model.encoder_frozen:
            model.encoder.eval()
        running_loss = 0.0
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        for step, (input_ids, mask, features, target) in enumerate(train_loader, start=1):
            logits = model(input_ids.to(device), mask.to(device), features.to(device))
            loss = loss_fn(logits, target.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item()
            if step % args.log_every == 0:
                print(
                    f"epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={running_loss / args.log_every:.4f} elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
                running_loss = 0.0

        validation_metrics, _ = evaluate(model, valid_loader, device)
        print(f"epoch={epoch} validation={json.dumps(validation_metrics)}", flush=True)
        if validation_metrics["f1"] > best_f1:
            best_f1 = validation_metrics["f1"]
            best_epoch = epoch
            model.encoder.save_pretrained(output_dir / "encoder", safe_serialization=True)
            tokenizer.save_pretrained(output_dir / "encoder")
            save_file(
                {key: value.detach().cpu().contiguous() for key, value in model.head.state_dict().items()},
                str(output_dir / "head.safetensors"),
            )
            (output_dir / "model_config.json").write_text(
                json.dumps(
                    {
                        "model_name": args.model_name,
                        "max_length": args.max_length,
                        "feature_names": FEATURE_NAMES,
                        "feature_mean": feature_mean.tolist(),
                        "feature_scale": feature_scale.tolist(),
                        "best_epoch": best_epoch,
                        "encoder_frozen": model.encoder_frozen,
                        "validation_metrics": validation_metrics,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    config_path = output_dir / "model_config.json"
    best_config = json.loads(config_path.read_text(encoding="utf-8"))
    best_encoder = AutoModel.from_pretrained(output_dir / "encoder", local_files_only=True)
    best_model = HybridCodeClassifier(
        best_encoder,
        len(FEATURE_NAMES),
        freeze_encoder=bool(best_config["encoder_frozen"]),
    ).to(device)
    from safetensors.torch import load_file

    best_model.head.load_state_dict(load_file(str(output_dir / "head.safetensors"), device=str(device)))
    test_metrics, _ = evaluate(best_model, test_loader, device)
    config = best_config
    config.update(
        {
            "test_metrics": test_metrics,
            "train_rows": len(train_records),
            "validation_rows": len(valid_records),
            "test_rows": len(test_records),
            "train_label_counts": dict(train_counts),
            "validation_label_counts": dict(valid_counts),
            "test_label_counts": dict(test_counts),
            "target_definition": "CodeXGLUE function-level defect detection; 1=defective, 0=non-defective",
            "training_device": str(device),
        }
    )
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"best_epoch={best_epoch} test_metrics={json.dumps(test_metrics)}", flush=True)
    print(f"saved_model={output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune CodeBERT on the local CodeXGLUE defect dataset.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--tokenize-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--unfreeze-encoder", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
