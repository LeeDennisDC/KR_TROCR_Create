"""Freeze a new, class-count-matched control/B2/B3-S OCR comparison."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import torch
from transformers import TrOCRProcessor

from src.gan.review_store import ReviewStore
from src.ocr.prepare_historical_training import digest, read_csv, write_csv
from src.ocr.prepare_ratio25 import SETTINGS
from src.ocr.source_sampling import SourceQuotaBatchSampler
from src.ocr.train import GlyphDataset

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/manifests/ocr/b3_common"
MODELS = {"control": "ocr_control_b3_common", "b2": "ocr_b2_b3_common",
          "b3s": "ocr_b3s_common"}
SOURCES = {"control": "b2_control", "b2": "b2_scheduled", "b3s": "b3_soft"}
EVALUATION = ROOT / "outputs/ocr_b3_common_comparison"


def match_generated(pools, labels):
    """Use the minimum approved count per class, never fill with rejected data."""
    grouped = {name: defaultdict(list) for name in pools}
    for name, rows in pools.items():
        for row in rows:
            if row["label"] not in labels:
                raise ValueError("Unexpected generated label")
            grouped[name][row["label"]].append(row)
    selected = {name: [] for name in pools}
    counts = []
    for label in sorted(labels):
        available = {name: sorted(grouped[name][label], key=lambda row: row["image_path"])
                     for name in pools}
        count = min(map(len, available.values()))
        counts.append({"label": label, **{name + "_available": len(rows)
                                         for name, rows in available.items()},
                       "matched_per_condition": count})
        for name, rows in available.items():
            selected[name].extend(rows[:count])
    return selected, counts


def close_b3_review():
    """Apply the established auto-pass/use and unreviewed/not-use policy to B3 only."""
    store = ReviewStore(ROOT / "data/review/gan_quality/review.csv")
    changes = []
    for row in store.rows:
        if row["model"] != "b3_soft" or row["decision"] != "미검수":
            continue
        cached = store.triage.get(row["image_path"])
        if cached is None:
            raise ValueError("Finish the two-view OCR triage before finalizing B3-S")
        if cached["auto_decision"] == "자동통과후보":
            decision, note = "사용", "[자동통과] 두 입력 OCR 일치; 수동 확정 정답 아님"
        elif cached["auto_decision"] == "자동제외":
            decision, note = "제외", "[자동제외] OCR 사전선별; 파일 삭제 없음"
        else:
            decision, note = "제외", "[미검수학습제외] 기존 정책에 따라 미확인 자료는 학습에 사용하지 않음"
        changes.append((row["image_path"], decision, note))
    if changes:
        store.update(changes)
    selected = []
    counts = Counter()
    for row in store.rows:
        if row["model"] != "b3_soft":
            continue
        counts[row["decision"]] += 1
        if row["decision"] == "사용":
            selected.append({"image_path": row["image_path"], "label": row["character"],
                             "source": "b3_soft", "selection_source": "ocr_auto"
                             if row["review_note"].startswith("[자동통과]")
                             else "human_review",
                             "file_sha256": row["file_sha256"]})
    return selected, dict(counts)


def inspect_datasets():
    processor = TrOCRProcessor.from_pretrained(ROOT / "models/ko_trocr", local_files_only=True)
    common_history = common_original = common_glyph_counts = None
    audits = {}
    review = {row["image_path"]: row for row in read_csv(ROOT / "data/review/gan_quality/review.csv")}
    for name in MODELS:
        path = OUTPUT / (name + ".csv")
        dataset = GlyphDataset(path, processor, 128, include_source=True)
        rows = dataset.rows
        if len({row["image_path"] for row in rows}) != len(rows):
            raise ValueError("Duplicate training paths")
        if any(row["source"] not in {"input", "historical", SOURCES[name]} for row in rows):
            raise ValueError("Unexpected training source")
        history = [row for row in rows if row["source"] == "historical"]
        original = [row for row in rows if row["source"] == "input"]
        glyph_counts = Counter(row["label"] for row in rows if row["source"] != "historical")
        if len(history) != 102 or len(original) != 2475:
            raise ValueError("Original/historical image counts changed")
        if common_history is not None and (history != common_history or original != common_original
                                           or glyph_counts != common_glyph_counts):
            raise ValueError("Originals, historical lines or per-character counts differ")
        common_history, common_original, common_glyph_counts = history, original, glyph_counts
        for row in rows:
            if row["source"] in {"input", "historical"}:
                continue
            current = review.get(row["image_path"], {})
            if (current.get("decision") != "사용" or current.get("character") != row["label"]
                    or current.get("file_sha256") != row["file_sha256"]):
                raise ValueError("Selected generated image is no longer approved")
        sampler = SourceQuotaBatchSampler(rows, 1, 16, 1000, .25, 4060)
        schedule = sampler.audit()
        for indices in islice(sampler, 16):
            sample = dataset[indices[0]]
            if sample["pixel_values"].shape != (3, 384, 384) or sample["labels"].shape != (128,):
                raise ValueError("Unexpected preprocessing shape")
        audits[name] = {"manifest_sha256": digest(path), "unique_images": len(rows),
                        "generated_images": len(rows) - 2577, **schedule}
        print(f"{name}: {len(rows)} images, {len(rows)-2577} generated; preprocessing and quotas OK", flush=True)
    for key in ("historical_schedule_sha256", "glyph_label_schedule_sha256"):
        if len({audit[key] for audit in audits.values()}) != 1:
            raise ValueError("Sample presentation schedules differ: " + key)
    return audits


def frozen_inputs():
    paths = ["data/historical/review.json", "data/review/gan_quality/review.csv",
             "data/review/gan_quality/ocr_triage.csv", "models/ko_trocr/vocab.txt",
             "data/evaluation/recognition_rois/manifest.csv",
             "models/b3_soft_diversity/generator.pt",
             "data/manifests/ocr/historical_ratio25/control.csv",
             "data/manifests/ocr/historical_ratio25/b2.csv",
             "data/manifests/ocr/historical_ratio25/protocol.json"]
    return {path: digest(ROOT / path) for path in paths}


def prepare():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError("Frozen B3 comparison already exists; use --check")
    previous = ROOT / "data/manifests/ocr/historical_ratio25"
    protocol = json.loads((previous / "protocol.json").read_text(encoding="utf-8"))
    if digest(ROOT / "data/historical/review.json") != protocol["review_sha256"]:
        raise ValueError("Historical review changed since ratio25 comparison")
    old = {name: read_csv(previous / (name + ".csv")) for name in ("control", "b2")}
    for name in old:
        if digest(previous / (name + ".csv")) != protocol["datasets"][name]["manifest_sha256"]:
            raise ValueError("Previous frozen manifest changed")
    checkpoint = torch.load(ROOT / "models/b3_soft_diversity/generator.pt",
                            map_location="cpu", weights_only=False)
    if checkpoint.get("epoch") != 600 or checkpoint.get("variant") != "b3_soft_diversity":
        raise ValueError("Use the final epoch 600 B3-S generator")
    b3, counts = close_b3_review()
    originals = [row for row in old["control"] if row["source"] == "input"]
    history = [row for row in old["control"] if row["source"] == "historical"]
    pools = {name: [row for row in rows if row["source"] == SOURCES[name]] for name, rows in old.items()}
    pools["b3s"] = b3
    selected, per_class = match_generated(pools, {row["label"] for row in originals})
    if not selected["b3s"]:
        raise ValueError("No matched generated images remain")
    OUTPUT.mkdir(parents=True)
    for name in MODELS:
        write_csv(OUTPUT / (name + ".csv"), originals + selected[name] + history)
    write_csv(OUTPUT / "matched_counts.csv", per_class, list(per_class[0]))
    audits = inspect_datasets()
    report = {"settings": SETTINGS, "models": MODELS, "initial_model": "models/ko_trocr",
              "datasets": audits, "b3_review_counts": counts,
              "selection": "Existing 1443 control/B2 pools capped by approved B3 count per character; path-sorted selection.",
              "historical_lines": 102, "input_images": 2475,
              "classes_with_generated": sum(row["matched_per_condition"] > 0 for row in per_class),
              "frozen_inputs": frozen_inputs(),
              "limitations": ["OCR-based filtering is not independent human accuracy.",
                              "Different generated subsets require new control/B2 OCR training.",
                              "Old 1443-image OCR models are not matched controls for this new subset.",
                              "Same writer/development ROIs, single-seed pilot; no B3 OCR result yet."]}
    (OUTPUT / "protocol.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"models": MODELS, "b3_review_counts": counts,
                      "matched_each": len(selected["b3s"]),
                      "classes_with_generated": report["classes_with_generated"]}, ensure_ascii=True, indent=2))


def check_ready():
    report = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    if report["settings"] != SETTINGS or report["models"] != MODELS:
        raise ValueError("Protocol configuration changed")
    for path, expected in report["frozen_inputs"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Frozen input changed: " + path)
    for name, expected in report["datasets"].items():
        if digest(OUTPUT / (name + ".csv")) != expected["manifest_sha256"]:
            raise ValueError("Frozen training manifest changed")
    for name in MODELS.values():
        destination = ROOT / "models" / name
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError("Model already exists: " + name)
    if EVALUATION.exists() and any(EVALUATION.iterdir()):
        raise FileExistsError("Evaluation directory already exists")
    if inspect_datasets() != report["datasets"]:
        raise ValueError("Preprocessing/sampling audit changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print("Preflight OK. GPU: " + torch.cuda.get_device_name(0), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check_ready()
    else:
        prepare()


if __name__ == "__main__":
    main()
