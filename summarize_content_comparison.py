"""Verify saved B3-C OCR training and predictions without inference/training."""

import json
import math
from collections import Counter

from src.gan.prepare_content import check as check_gan
from src.ocr.evaluate import edit_counts, normalize
from src.ocr.prepare_content_comparison import ROOT, OUTPUT, MODELS, EVALUATION, verify_training_loop_unchanged
from src.ocr.prepare_historical_training import digest, read_csv, write_csv


def main():
    check_gan()
    verify_training_loop_unchanged()
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    for path, expected in protocol["frozen_inputs"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Frozen input changed: " + path)
    training, inputs = [], {}
    for condition, model in MODELS.items():
        manifest = OUTPUT / (condition + ".csv")
        config = json.loads((ROOT / "models" / model / "experiment_config.json").read_text(encoding="utf-8"))
        if (ROOT / config["train_manifest"]).resolve() != manifest.resolve() or (ROOT / config["model_dir"]).resolve() != (ROOT / "models/ko_trocr").resolve():
            raise ValueError("Training/initial model path mismatch")
        if digest(manifest) != protocol["datasets"][condition]["manifest_sha256"] or digest(manifest) != config["manifest_sha256"]:
            raise ValueError("Manifest SHA mismatch")
        if any(config[key] != value for key, value in protocol["settings"].items()):
            raise ValueError("Controlled settings changed")
        sampling = {k: v for k, v in protocol["datasets"][condition].items()
                    if k not in {"manifest_sha256", "unique_images", "generated_images"}}
        if config["images"] != 4072 or config["sampling"] != sampling:
            raise ValueError("Sampling plan changed")
        for row in read_csv(manifest):
            inputs[row["image_path"]] = row["file_sha256"]
        history = read_csv(ROOT / "models" / model / "training_loss.csv")
        if [int(r["update_attempt"]) for r in history] != list(range(1, 1001)):
            raise ValueError("Incomplete update history")
        if any(not math.isfinite(float(r["mean_train_loss"])) or int(r["historical_samples"]) != 4 or
               int(r["glyph_samples"]) != 12 or r["optimizer_step_skipped"] not in {"0", "1"} for r in history):
            raise ValueError("Invalid loss or observed source quota")
        skipped = sum(int(r["optimizer_step_skipped"]) for r in history)
        training.append({"model": model, "attempts": 1000, "actual_updates": 1000 - skipped,
            "amp_skipped": skipped, "historical_presentations": 4000, "glyph_presentations": 12000,
            "weights_sha256": digest(ROOT / "models" / model / "model.safetensors"),
            "manifest_sha256": digest(manifest), "last_train_loss": history[-1]["mean_train_loss"]})
    for path, expected in inputs.items():
        if digest(ROOT / path) != expected:
            raise ValueError("Training image changed: " + path)
    evaluation = json.loads((EVALUATION / "evaluation_config.json").read_text(encoding="utf-8"))
    manifest = ROOT / "data/evaluation/recognition_rois/manifest.csv"
    if digest(manifest) != evaluation["manifest_sha256"] or set(evaluation["models"]) != set(MODELS.values()) or evaluation["max_new_tokens"] != 128:
        raise ValueError("Evaluation configuration mismatch")
    references = {r["region_id"]: r for r in read_csv(manifest) if "[판독불가]" not in r["text"] and normalize(r["text"])}
    if len(references) != 39:
        raise ValueError("Expected 39 evaluable development regions")
    for row in references.values():
        if digest(ROOT / row["image_path"]) != row["sha256"]:
            raise ValueError("Evaluation crop changed")
    predictions = read_csv(EVALUATION / "predictions.csv")
    summaries = read_csv(EVALUATION / "summary.csv")
    if len(predictions) != 117 or len(summaries) != 3 or {r["model"] for r in summaries} != set(MODELS.values()):
        raise ValueError("Incomplete evaluation")
    totals = {model: Counter() for model in MODELS.values()}
    grouped = {model: {} for model in MODELS.values()}
    for row in predictions:
        model, region = row["model"], row["region_id"]
        if model not in grouped or region not in references or region in grouped[model] or row["reference"] != references[region]["text"]:
            raise ValueError("Prediction/reference mismatch or duplicate")
        if (EVALUATION / model / (region + ".txt")).read_text(encoding="utf-8") != row["prediction"]:
            raise ValueError("TXT and prediction CSV disagree")
        grouped[model][region] = row
        total = totals[model]
        total["regions"] += 1
        total["exact_match_regions"] += normalize(row["reference"]) == normalize(row["prediction"])
        total["truncated_regions"] += row["truncated"].lower() == "true"
        for prefix, no_space in (("strict", False), ("no_space", True)):
            reference, prediction = normalize(row["reference"], no_space), normalize(row["prediction"], no_space)
            counts = edit_counts(reference, prediction)
            for key, value in zip(("S", "D", "I", "N"), (*counts, len(reference))):
                if int(row[prefix + "_" + key]) != value:
                    raise ValueError("Edit count mismatch")
                total[prefix + "_" + key] += value
            if not math.isclose(float(row[prefix + "_CER"]), sum(counts) / len(reference)):
                raise ValueError("Per-region CER mismatch")
    for row in summaries:
        model = row["model"]
        if set(grouped[model]) != set(references) or any(int(row[k]) != value for k, value in totals[model].items()):
            raise ValueError("Summary count mismatch")
        for prefix in ("strict", "no_space"):
            cer = sum(totals[model][prefix + "_" + k] for k in ("S", "D", "I")) / totals[model][prefix + "_N"]
            if not math.isclose(cer, float(row[prefix + "_CER"])):
                raise ValueError("Summary CER mismatch")
    paired = []
    for baseline in (MODELS["control"], MODELS["b2"]):
        for prefix in ("strict", "no_space"):
            differences = [sum(int(row[prefix + "_" + k]) - int(grouped[baseline][region][prefix + "_" + k])
                               for k in ("S", "D", "I")) for region, row in grouped[MODELS["b3c"]].items()]
            paired.append({"baseline": baseline, "metric": prefix, "b3c_minus_baseline_errors": sum(differences),
                "CER_difference_percentage_points": sum(differences) / totals[baseline][prefix + "_N"] * 100,
                "b3c_fewer_error_regions": sum(v < 0 for v in differences),
                "b3c_more_error_regions": sum(v > 0 for v in differences), "tied_regions": sum(v == 0 for v in differences)})
    write_csv(EVALUATION / "training_verification.csv", training, list(training[0]))
    write_csv(EVALUATION / "paired_comparison.csv", paired, list(paired[0]))
    report = {"verified": True, "training": training, "comparisons": paired, "predictions_verified": 117,
              "evidence_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in (
                  OUTPUT / "protocol.json", EVALUATION / "summary.csv", EVALUATION / "predictions.csv", EVALUATION / "evaluation_config.json")},
              "conclusion": "B3-C ties control in strict CER and has one fewer no-space edit; stable OCR superiority is not established.",
              "limitations": ["Single seed, 39 development ROIs, no independent-document superiority claim.",
                              "Actual optimizer updates can differ due to AMP skips.",
                              "Training Q2 loss and OCR-based selection are not independent accuracy."]}
    (EVALUATION / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"training": training, "comparisons": paired}, indent=2))


if __name__ == "__main__":
    main()
