"""Freeze matched OCR manifests for the approved source-clean B3-C comparison."""

import argparse
import ast
import csv
import json
from collections import Counter
from itertools import islice

import torch
from transformers import TrOCRProcessor

from src.gan.prepare_content import ROOT, OUTPUT as GAN_OUTPUT, check as check_gan, sha256
from src.gan.review_store import ReviewStore
from src.ocr.content_train import GlyphDataset
from src.ocr.prepare_b3_comparison import match_generated
from src.ocr.prepare_historical_training import read_csv, write_csv
from src.ocr.prepare_ratio25 import SETTINGS
from src.ocr.source_sampling import SourceQuotaBatchSampler

OUTPUT = ROOT / "data/manifests/ocr/b3c_common"
REVIEW = ROOT / "data/review/gan_quality/b3c_pilot"
MODELS = {"control": "ocr_control_b3c_clean", "b2": "ocr_b2_b3c_clean", "b3c": "ocr_b3c_clean"}
SOURCES = {"control": "b3c_control_clean", "b2": "b3c_b2_clean", "b3c": "b3c_content_clean"}
EVALUATION = ROOT / "outputs/ocr_b3c_common_comparison"


def verify_training_loop_unchanged():
    trees = [ast.parse((ROOT / relative).read_text(encoding="utf-8"))
             for relative in ("src/ocr/train.py", "src/ocr/content_train.py")]
    for function in ("encode_label", "parse_args", "main"):
        nodes = [next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function)
                 for tree in trees]
        if ast.dump(nodes[0]) != ast.dump(nodes[1]):
            raise ValueError("OCR optimization/label/argument logic changed: " + function)


def close_review():
    store = ReviewStore(REVIEW / "review.csv")
    if set(row["model"] for row in store.rows) != set(SOURCES.values()) or len(store.rows) != 13875:
        raise ValueError("Expected all three 4625-image review sets")
    changes = []
    for row in store.rows:
        cached = store.triage.get(row["image_path"])
        if cached is None:
            raise ValueError("Finish all two-view OCR predictions before freezing review")
        if row["decision"] != "미검수":
            continue
        decision = "사용" if cached["auto_decision"] == "자동통과후보" else "제외"
        note = ("[자동통과] 두 입력 OCR 일치; 수동 확정 정답 아님" if decision == "사용" else
                "[자동제외] OCR 사전선별; 파일 삭제 없음" if cached["auto_decision"] == "자동제외" else
                "[미검수학습제외] 기존 정책에 따라 미확인 자료는 학습에 사용하지 않음")
        changes.append((row["image_path"], decision, note))
    if changes:
        store.update(changes)
    pools = {condition: [] for condition in MODELS}
    counts = {}
    for condition, source in SOURCES.items():
        rows = [r for r in store.rows if r["model"] == source]
        counts[condition] = dict(Counter(r["decision"] for r in rows))
        for row in rows:
            if row["decision"] == "사용":
                pools[condition].append({"image_path": row["image_path"], "label": row["character"],
                    "source": source, "selection_source": "ocr_auto" if row["review_note"].startswith("[자동통과]") else "human_review",
                    "file_sha256": row["file_sha256"]})
    return pools, counts


def frozen_files():
    names = ["data/manifests/gan_b3c/protocol.json", "data/manifests/gan_b3c_clean.csv",
             "data/manifests/ocr/historical_ratio25/control.csv", "data/manifests/ocr/historical_ratio25/protocol.json",
             "data/historical/review.json", "data/evaluation/recognition_rois/manifest.csv",
             "data/review/gan_quality/b3c_pilot/quality_protocol.json",
             "data/review/gan_quality/b3c_pilot/review.csv", "data/review/gan_quality/b3c_pilot/ocr_triage.csv",
             "src/ocr/prepare_content_comparison.py", "src/ocr/content_train.py", "src/ocr/train.py",
             "src/ocr/source_sampling.py", "src/ocr/historical_data.py", "src/ocr/prepare_b3_comparison.py",
             "src/ocr/content_evaluate.py", "src/ocr/evaluate.py", "B3C_OCR_train.cmd"]
    names.extend("models/ko_trocr/" + p for p in ("model.safetensors", "config.json", "tokenizer.json",
                                               "vocab.txt", "preprocessor_config.json"))
    for source in SOURCES.values():
        names.extend(["data/generated/" + source + "/generation.json", "models/" + source + "/generator.pt"])
    return {name: sha256(ROOT / name) for name in names}


def inspect_datasets():
    verify_training_loop_unchanged()
    processor = TrOCRProcessor.from_pretrained(ROOT / "models/ko_trocr", local_files_only=True)
    review = ReviewStore(REVIEW / "review.csv").by_path
    common = None
    audits = {}
    for condition in MODELS:
        manifest = OUTPUT / (condition + ".csv")
        dataset = GlyphDataset(manifest, processor, 128, include_source=True)
        rows = dataset.rows
        if len({r["image_path"] for r in rows}) != len(rows):
            raise ValueError("Duplicate training paths")
        original = [r for r in rows if r["source"] == "input"]
        history = [r for r in rows if r["source"] == "historical"]
        glyph_counts = Counter(r["label"] for r in rows if r["source"] != "historical")
        if len(original) != 2448 or len(history) != 102:
            raise ValueError("Expected 2448 originals and 102 historical lines")
        signature = (original, history, glyph_counts)
        if common is not None and signature != common:
            raise ValueError("Originals, history or per-class glyph counts differ")
        common = signature
        for row in rows:
            if row["source"] in {"input", "historical"}:
                continue
            accepted = review.get(row["image_path"], {})
            if (row["source"] != SOURCES[condition] or accepted.get("decision") != "사용" or
                    accepted.get("character") != row["label"] or accepted.get("file_sha256") != row["file_sha256"]):
                raise ValueError("Generated row lacks valid review approval")
        sampler = SourceQuotaBatchSampler(rows, 1, 16, 1000, .25, 4060)
        for indices in islice(sampler, 16):
            sample = dataset[indices[0]]
            if sample["pixel_values"].shape != (3, 384, 384) or sample["labels"].shape != (128,):
                raise ValueError("Unexpected OCR preprocessing shape")
        audits[condition] = {"manifest_sha256": sha256(manifest), "unique_images": len(rows),
                             "generated_images": len(rows) - 2550, **sampler.audit()}
        print(f"{condition}: images={len(rows)}; generated={len(rows)-2550}; preprocessing/quotas OK", flush=True)
    for key in ("historical_schedule_sha256", "glyph_label_schedule_sha256"):
        if len({a[key] for a in audits.values()}) != 1:
            raise ValueError("Source presentation schedules differ: " + key)
    return audits


def prepare():
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError("Comparison already frozen; use --check")
    gan = check_gan()
    quality = json.loads((REVIEW / "quality_protocol.json").read_text(encoding="utf-8"))
    triage = json.loads((REVIEW / "triage_summary.json").read_text(encoding="utf-8"))
    if (quality["threshold"], quality["reject_threshold"], triage["threshold"], triage["reject_threshold"]) != (.95, .98, .95, .98):
        raise ValueError("Use the approved common OCR selection thresholds")
    for relative, expected in quality["source_sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError("Quality recognizer/code or previous human review changed: " + relative)
    if quality["gan_protocol_sha256"] != sha256(GAN_OUTPUT / "protocol.json"):
        raise ValueError("Quality review refers to a different GAN protocol")
    old_path = ROOT / "data/manifests/ocr/historical_ratio25/control.csv"
    old_protocol = json.loads((old_path.parent / "protocol.json").read_text(encoding="utf-8"))
    if sha256(old_path) != old_protocol["datasets"]["control"]["manifest_sha256"]:
        raise ValueError("Historical source manifest changed")
    if sha256(ROOT / "data/historical/review.json") != old_protocol["review_sha256"]:
        raise ValueError("Historical review changed")
    history = [r for r in read_csv(old_path) if r["source"] == "historical"]
    originals = [{"image_path": r["image_path"], "label": r["character"], "source": "input",
                  "selection_source": "input", "file_sha256": r["sha256"]} for r in gan["images"]]
    pools, counts = close_review()
    selected, per_class = match_generated(pools, set(gan["labels"]))
    if not selected["b3c"]:
        raise ValueError("No matched generated samples remain")
    OUTPUT.mkdir(parents=True)
    for condition in MODELS:
        write_csv(OUTPUT / (condition + ".csv"), originals + selected[condition] + history)
    write_csv(OUTPUT / "matched_counts.csv", per_class, list(per_class[0]))
    report = {"settings": SETTINGS, "models": MODELS, "sources": SOURCES,
              "initial_model": "models/ko_trocr", "datasets": inspect_datasets(),
              "input_images": 2448, "historical_lines": 102, "review_counts": counts,
              "classes_with_generated": sum(r["matched_per_condition"] > 0 for r in per_class),
              "frozen_inputs": frozen_files(), "gan_protocol_sha256": sha256(GAN_OUTPUT / "protocol.json"),
              "selection": "Same existing two-view OCR policy; unreviewed excluded; minimum count per class across three fresh sets; sorted path selection.",
              "limitations": ["Frozen OCR selection is not independent human accuracy.",
                              "185 modern no-final glyph classes; 39 development ROIs; single-seed pilot.",
                              "No new OCR training or CER result yet."]}
    (OUTPUT / "protocol.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"models": MODELS, "review_counts": counts, "matched_each": len(selected["b3c"])}, ensure_ascii=False))


def check_ready():
    check_gan()
    report = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    if report["settings"] != SETTINGS or report["models"] != MODELS or report["sources"] != SOURCES:
        raise ValueError("Controlled OCR settings changed")
    for path, expected in report["frozen_inputs"].items():
        if sha256(ROOT / path) != expected:
            raise ValueError("Frozen input changed: " + path)
    for model in MODELS.values():
        folder = ROOT / "models" / model
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError("Preserve completed/partial OCR model: " + model)
    if EVALUATION.exists() and any(EVALUATION.iterdir()):
        raise FileExistsError("Preserve existing OCR evaluation")
    if inspect_datasets() != report["datasets"]:
        raise ValueError("Dataset/sampling audit differs")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print("B3-C OCR preflight OK; no optimizer updates.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check_ready()
    else:
        prepare()


if __name__ == "__main__":
    main()
