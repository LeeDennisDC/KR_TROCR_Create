"""OCR data loading copy; only the generated-input allowlist differs."""

import argparse
import csv
import hashlib
import json
import random
import unicodedata
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.ocr.source_sampling import SourceQuotaBatchSampler

ROOT = Path(__file__).resolve().parents[2]


def encode_label(tokenizer, text, max_length):
    ids = tokenizer(unicodedata.normalize("NFD", text), add_special_tokens=False)["input_ids"]
    if not ids or tokenizer.unk_token_id in ids:
        raise ValueError(f"Tokenizer cannot represent label: {text!r}")
    ids = ids + [tokenizer.sep_token_id]
    if len(ids) > max_length:
        raise ValueError(f"Label would be truncated: {text!r}")
    return ids + [-100] * (max_length - len(ids))


class GlyphDataset(Dataset):
    def __init__(self, manifest, processor, max_length=16, include_source=False):
        self.processor = processor
        self.include_source = include_source
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            self.rows = list(csv.DictReader(file))
        if not self.rows:
            raise ValueError("Empty training manifest")
        allowed = [ROOT / "data/input", *(ROOT / "data/generated" / model
                   for model in ("gan_real_teacher_control", "gan_real_teacher_b2", "gan_real_teacher_q2", "gan_real_teacher_q3"))]
        self.labels = []
        historical_root = (ROOT / "data/historical/lines").resolve()
        historical_approved = None
        for row in self.rows:
            path = (ROOT / row["image_path"]).resolve()
            if path.is_relative_to(historical_root):
                if historical_approved is None:
                    from src.ocr.historical_data import approved_training_rows
                    historical_approved = approved_training_rows(with_sources=True)
                if historical_approved.get(path) != (row["label"], row.get("selection_source")):
                    raise ValueError("Historical label/crop is not currently approved: " + str(path))
            elif not any(path.is_relative_to(directory.resolve()) for directory in allowed):
                raise ValueError("Only input/selected generated images are permitted: " + str(path))
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
                raise ValueError("Training image changed; rebuild manifest: " + str(path))
            self.labels.append(torch.tensor(encode_label(processor.tokenizer, row["label"], max_length)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(ROOT / self.rows[index]["image_path"]) as image:
            pixels = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values[0]
        result = {"pixel_values": pixels, "labels": self.labels[index]}
        if self.include_source:
            result["is_historical"] = torch.tensor(self.rows[index]["source"] == "historical")
        return result

