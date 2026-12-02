"""Freeze and validate the user-approved 25% historical-source experiment."""

import argparse
import json

from transformers import TrOCRProcessor

from src.ocr.prepare_historical_training import ROOT, digest
from src.ocr.source_sampling import SourceQuotaBatchSampler
from src.ocr.train import GlyphDataset

SOURCE = ROOT / "data/manifests/ocr/historical_comparison"
OUTPUT = ROOT / "data/manifests/ocr/historical_ratio25"
MODELS = {"d0": "ocr_d0_hist25", "control": "ocr_control_hist25", "b2": "ocr_b2_hist25"}
SETTINGS = {"batch_size": 1, "gradient_accumulation": 16, "max_steps": 1000,
            "historical_fraction": .25, "seed": 4060, "max_label_length": 128,
            "learning_rate": .00002, "train_encoder": False}


def inspect_datasets(directory):
    processor = TrOCRProcessor.from_pretrained(ROOT / "models/ko_trocr", local_files_only=True)
    common = None
    audits = {}
    for name in MODELS:
        path = directory / (name + ".csv")
        dataset = GlyphDataset(path, processor, SETTINGS["max_label_length"], include_source=True)
        rows = dataset.rows
        if len({r["image_path"] for r in rows}) != len(rows):
            raise ValueError("Duplicate image paths in frozen manifest")
        allowed = {"input", "historical"}
        if name != "d0":
            allowed.add("b2_control" if name == "control" else "b2_scheduled")
        if any(row["source"] not in allowed for row in rows):
            raise ValueError("Unexpected data source in condition: " + name)
        lines = [(r["image_path"], r["label"], r["file_sha256"], r["selection_source"])
                 for r in rows if r["source"] == "historical"]
        if common is not None and lines != common:
            raise ValueError("Historical input list/order differs across conditions")
        common = lines
        sampler = SourceQuotaBatchSampler(rows, 1, 16, 1000, .25, 4060)
        audit = sampler.audit()
        # Exercise actual image preprocessing and source metadata for one full
        # accumulated group, without loading a model or running any training.
        historical_count = 0
        for _, indices in zip(range(16), sampler):
            sample = dataset[indices[0]]
            if tuple(sample["pixel_values"].shape) != (3, 384, 384):
                raise ValueError("Unexpected processor image shape")
            if tuple(sample["labels"].shape) != (128,):
                raise ValueError("Unexpected label shape")
            historical_count += int(sample["is_historical"].item())
        if historical_count != 4:
            raise ValueError("Actual dataset source metadata does not match quota")
        audits[name] = {"unique_images": len(rows), "unique_historical_lines": len(lines),
                        "manifest_sha256": digest(path), **audit}
        print(f"{name}: {len(rows)} unique images; 4 historical + 12 glyph samples per update; preprocessing OK", flush=True)
    if len({a["historical_schedule_sha256"] for a in audits.values()}) != 1:
        raise ValueError("Historical identities/positions differ across conditions")
    if audits["control"]["glyph_label_schedule_sha256"] != audits["b2"]["glyph_label_schedule_sha256"]:
        raise ValueError("Control/B2 glyph label presentations differ")
    return audits


def prepare():
    baseline = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    if digest(ROOT / "data/historical/review.json") != baseline["review_sha256"]:
        raise ValueError("Historical review changed since the preceding experiment")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        source = SOURCE / (name + ".csv")
        if digest(source) != baseline["datasets"][name]["manifest_sha256"]:
            raise ValueError("Previous comparison manifest changed")
        target = OUTPUT / source.name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError("Frozen dataset already exists with different content")
        target.write_bytes(source.read_bytes())
    audits = inspect_datasets(OUTPUT)
    report = {"date": "2026-11-27", "settings": SETTINGS, "models": MODELS,
              "initial_model": "models/ko_trocr", "datasets": audits,
              "review_sha256": baseline["review_sha256"],
              "vocabulary_sha256": digest(ROOT / "models/ko_trocr/vocab.txt"),
              "evaluation_manifest_sha256": digest(ROOT / "data/evaluation/recognition_rois/manifest.csv"),
              "change": "Sampling only: exact 4 historical + 12 glyph examples per attempted accumulated update.",
              "scope": "Existing 102 historical lines, not newly generated samples; development experiment, no performance result yet."}
    (OUTPUT / "protocol.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Protocol and sample schedule verified; no training performed.", flush=True)


def check_ready():
    report = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    if report["settings"] != SETTINGS:
        raise ValueError("Protocol settings differ from implementation")
    for path, key in ((ROOT / "data/historical/review.json", "review_sha256"),
                      (ROOT / "models/ko_trocr/vocab.txt", "vocabulary_sha256"),
                      (ROOT / "data/evaluation/recognition_rois/manifest.csv", "evaluation_manifest_sha256")):
        if digest(path) != report[key]:
            raise ValueError("Frozen input changed: " + str(path))
    for name in MODELS:
        if digest(OUTPUT / (name + ".csv")) != report["datasets"][name]["manifest_sha256"]:
            raise ValueError("Frozen manifest changed")
        destination = ROOT / "models" / MODELS[name]
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError("Existing model will not be overwritten: " + str(destination))
    evaluation = ROOT / "outputs/ocr_hist25_comparison"
    if evaluation.exists() and any(evaluation.iterdir()):
        raise FileExistsError("Existing evaluation will not be overwritten")
    if inspect_datasets(OUTPUT) != report["datasets"]:
        raise ValueError("Sampling audit changed")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU-enabled venv/CUDA unavailable")
    print("Preflight OK. GPU: " + torch.cuda.get_device_name(0), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only check; no training")
    if parser.parse_args().check:
        check_ready()
    else:
        prepare()


if __name__ == "__main__":
    main()
