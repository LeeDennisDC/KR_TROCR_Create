"""Prepare a fixed OCR comparison with unsupported historical lines excluded."""

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

from transformers import TrOCRProcessor

from src.ocr.historical_data import approved_training_rows, load, usable
from src.ocr.train import encode_label

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/manifests/ocr/historical_comparison"
FIELDS = ["image_path", "label", "source", "selection_source", "file_sha256"]
BASES = {"d0": "d0_original.csv", "control": "d1_control_matched.csv",
         "b2": "d2_b2_matched.csv", "b0_aux": "d1_b0_full.csv"}
MODEL_NAMES = ("ocr_d0_historical", "ocr_control_historical", "ocr_b2_historical")
MAX_LABEL_LENGTH = 128


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=FIELDS):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def filter_supported(rows, tokenizer, max_length=MAX_LABEL_LENGTH):
    supported, excluded = [], []
    for row in rows:
        label = row["label"]
        if not usable(label):
            raise ValueError("Unresolved label: " + row["image_path"])
        normalized = unicodedata.normalize("NFD", label)
        ids = tokenizer(normalized, add_special_tokens=False)["input_ids"]
        if tokenizer.unk_token_id in ids:
            missing = sorted({char for char in label if tokenizer.unk_token_id in tokenizer(
                unicodedata.normalize("NFD", char), add_special_tokens=False)["input_ids"]})
            excluded.append({**row, "reason": "unsupported_tokenizer_label",
                             "missing_characters": "".join(missing)})
            continue
        # Length problems are errors, not an excuse to silently truncate/exclude.
        encode_label(tokenizer, label, max_length)
        supported.append(row)
    return supported, excluded


def combine(base, historical):
    paths = [row["image_path"] for row in base + historical]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate training image path")
    return [*base, *historical]


def validate_pixels(rows):
    for row in rows:
        if digest(ROOT / row["image_path"]) != row["file_sha256"]:
            raise ValueError("Image changed; rebuild manifests: " + row["image_path"])


def prepare():
    data = load()
    if any(row["status"] == "pending" for row in data["rows"]):
        raise ValueError("Finish or explicitly exclude pending historical reviews first")
    approved = approved_training_rows(with_sources=True)
    historical = read_csv(ROOT / "data/manifests/ocr/historical_approved.csv")
    seen = {(ROOT / r["image_path"]).resolve(): (r["label"], r["selection_source"]) for r in historical}
    if seen != approved or len(seen) != len(historical):
        raise ValueError("Historical export is stale; export the review again first")
    validate_pixels(historical)
    processor = TrOCRProcessor.from_pretrained(ROOT / "models/ko_trocr", local_files_only=True)
    supported, excluded = filter_supported(historical, processor.tokenizer)
    if not supported:
        raise ValueError("No representable historical lines")
    # Validate all inputs before writing the new experiment's files.
    bases = {name: read_csv(ROOT / "data/manifests/ocr" / filename) for name, filename in BASES.items()}
    for rows in bases.values():
        validate_pixels(rows)
        for row in rows:
            path = (ROOT / row["image_path"]).resolve()
            allowed = [ROOT / "data/input", *(ROOT / "data/generated" / model
                       for model in ("b0_baseline", "b2_control", "b2_scheduled"))]
            if not any(path.is_relative_to(parent.resolve()) for parent in allowed):
                raise ValueError("Unexpected base training path")
            encode_label(processor.tokenizer, row["label"], MAX_LABEL_LENGTH)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "historical_supported.csv", supported)
    write_csv(OUTPUT / "historical_excluded.csv", excluded,
              FIELDS + ["reason", "missing_characters"])
    report = {
        "date": "2026-11-27", "policy": "User selected exclusion of unsupported lines, without changing vocabulary/labels.",
        "review_sha256": digest(ROOT / "data/historical/review.json"),
        "historical_export_sha256": digest(ROOT / "data/manifests/ocr/historical_approved.csv"),
        "approved_lines": len(historical), "used_lines": len(supported), "unsupported_lines": len(excluded),
        "historical_sources": dict(Counter(r["selection_source"] for r in supported)),
        "max_label_length": MAX_LABEL_LENGTH,
        "longest_historical_label_with_eos": max(sum(i != -100 for i in encode_label(
            processor.tokenizer, r["label"], MAX_LABEL_LENGTH)) for r in supported),
        "initial_model": "models/ko_trocr", "max_steps": 1000, "seed": 4060,
        "sampling": "Uniform shuffled combined images; no oversampling or source balancing.",
        "evaluation": "Existing 39 held-out development ROIs, unchanged; not an independent final test.",
        "datasets": {},
    }
    for name, base in bases.items():
        rows = combine(base, supported)
        path = OUTPUT / (name + ".csv")
        write_csv(path, rows)
        report["datasets"][name] = {"images": len(rows), "sources": dict(Counter(r["source"] for r in rows)),
                                    "historical_fraction": len(supported) / len(rows),
                                    "manifest_sha256": digest(path),
                                    "base_manifest": BASES[name],
                                    "base_manifest_sha256": digest(ROOT / "data/manifests/ocr" / BASES[name])}
    report["vocabulary_sha256"] = digest(ROOT / "models/ko_trocr/vocab.txt")
    (OUTPUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))


def check_ready():
    """Read-only checks immediately before the user starts long training runs."""
    report = json.loads((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    if digest(ROOT / "data/historical/review.json") != report["review_sha256"]:
        raise ValueError("Review changed; rerun preparation first")
    if digest(ROOT / "models/ko_trocr/vocab.txt") != report["vocabulary_sha256"]:
        raise ValueError("Tokenizer vocabulary changed")
    for name in MODEL_NAMES:
        directory = ROOT / "models" / name
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("Existing experiment will not be overwritten: " + str(directory))
    processor = TrOCRProcessor.from_pretrained(ROOT / "models/ko_trocr", local_files_only=True)
    from src.ocr.train import GlyphDataset
    common = None
    for name in ("d0", "control", "b2"):
        path = OUTPUT / (name + ".csv")
        if digest(path) != report["datasets"][name]["manifest_sha256"]:
            raise ValueError("Training manifest changed")
        dataset = GlyphDataset(path, processor, report["max_label_length"])
        lines = {(r["image_path"], r["label"], r["file_sha256"], r["selection_source"])
                 for r in dataset.rows if r["source"] == "historical"}
        if common is not None and common != lines:
            raise ValueError("Historical inputs differ across conditions")
        common = lines
        print(f"{name}: verified {len(dataset)} samples, {len(lines)} historical lines", flush=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate the installed GPU-enabled venv")
    print("Preflight OK; GPU: " + torch.cuda.get_device_name(0), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only validation; no training")
    args = parser.parse_args()
    if args.check:
        check_ready()
    else:
        prepare()


if __name__ == "__main__":
    main()
