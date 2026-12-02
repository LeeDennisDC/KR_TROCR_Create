"""Verify completed B3-common runs and summarize saved predictions, without inference."""

import json
import math
from collections import Counter

from src.ocr.evaluate import edit_counts, normalize
from src.ocr.prepare_b3_comparison import MODELS, OUTPUT, ROOT
from src.ocr.prepare_historical_training import digest, read_csv, write_csv


def main():
    directory = ROOT / "outputs/ocr_b3_common_comparison"
    protocol = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    for path, expected in protocol["frozen_inputs"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Frozen input changed: " + path)
    training = []
    inputs = {}
    for name, model in MODELS.items():
        path = OUTPUT / (name + ".csv")
        manifest_sha = digest(path)
        config_path = ROOT / "models" / model / "experiment_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if ((ROOT / config["train_manifest"]).resolve() != path.resolve()
                or (ROOT / config["model_dir"]).resolve() != (ROOT / "models/ko_trocr").resolve()):
            raise ValueError("Training manifest path or initial model differs")
        if manifest_sha != protocol["datasets"][name]["manifest_sha256"] or manifest_sha != config["manifest_sha256"]:
            raise ValueError("Training manifest mismatch: " + name)
        for key, value in protocol["settings"].items():
            if config[key] != value:
                raise ValueError("Training setting mismatch: " + key)
        if config["images"] != 3914 or config["sampling"] != {
            key: value for key, value in protocol["datasets"][name].items()
            if key not in {"manifest_sha256", "unique_images", "generated_images"}
        }:
            raise ValueError("Training data/sampling mismatch")
        rows = read_csv(path)
        for row in rows:
            inputs[row["image_path"]] = row["file_sha256"]
        losses = read_csv(ROOT / "models" / model / "training_loss.csv")
        if [int(row["update_attempt"]) for row in losses] != list(range(1, 1001)):
            raise ValueError("Incomplete training: " + model)
        if any(not math.isfinite(float(row["mean_train_loss"]))
               or int(row["historical_samples"]) != 4 or int(row["glyph_samples"]) != 12
               or row["optimizer_step_skipped"] not in {"0", "1"} for row in losses):
            raise ValueError("Invalid training loss/source quota")
        skipped = sum(int(row["optimizer_step_skipped"]) for row in losses)
        weights = ROOT / "models" / model / "model.safetensors"
        training.append({"model": model, "attempts": len(losses), "actual_updates": 1000-skipped,
                         "amp_skipped": skipped, "historical_presentations": 4000,
                         "glyph_presentations": 12000, "manifest_sha256": manifest_sha,
                         "weights_sha256": digest(weights), "last_train_loss": losses[-1]["mean_train_loss"]})
    for path, expected in inputs.items():
        if digest(ROOT / path) != expected:
            raise ValueError("Training image changed: " + path)
    evaluation = json.loads((directory / "evaluation_config.json").read_text(encoding="utf-8"))
    manifest = ROOT / "data/evaluation/recognition_rois/manifest.csv"
    if digest(manifest) != evaluation["manifest_sha256"]:
        raise ValueError("Evaluation manifest changed")
    references = {row["region_id"]: row for row in read_csv(manifest)}
    for row in references.values():
        if digest(ROOT / row["image_path"]) != row["sha256"]:
            raise ValueError("Evaluation image changed")
    predictions = read_csv(directory / "predictions.csv")
    summaries = read_csv(directory / "summary.csv")
    expected_models = {"ocr_d0_hist25", *MODELS.values()}
    if {row["model"] for row in summaries} != expected_models or len(predictions) != 156:
        raise ValueError("Incomplete evaluation")
    totals = {model: Counter() for model in expected_models}
    by_model = {model: {} for model in expected_models}
    for row in predictions:
        model, region = row["model"], row["region_id"]
        if region in by_model[model] or row["reference"] != references[region]["text"]:
            raise ValueError("Duplicate region or changed reference")
        if (directory / model / (region + ".txt")).read_text(encoding="utf-8") != row["prediction"]:
            raise ValueError("Saved TXT and prediction CSV differ")
        by_model[model][region] = row
        totals[model]["regions"] += 1
        totals[model]["exact_match_regions"] += normalize(row["reference"]) == normalize(row["prediction"])
        totals[model]["truncated_regions"] += row["truncated"].lower() == "true"
        for prefix, no_space in (("strict", False), ("no_space", True)):
            ref, pred = normalize(row["reference"], no_space), normalize(row["prediction"], no_space)
            counts = edit_counts(ref, pred)
            for key, value in zip(("S", "D", "I", "N"), (*counts, len(ref))):
                if int(row[prefix + "_" + key]) != value:
                    raise ValueError("Saved edit counts differ")
                totals[model][prefix + "_" + key] += value
            if not math.isclose(float(row[prefix + "_CER"]), sum(counts)/len(ref)):
                raise ValueError("Region CER differs")
    for row in summaries:
        model = row["model"]
        if set(by_model[model]) != set(references):
            raise ValueError("Evaluated region sets differ")
        if any(int(row[key]) != value for key, value in totals[model].items()):
            raise ValueError("Summary counts differ")
        for prefix in ("strict", "no_space"):
            cer = sum(totals[model][prefix + "_" + key] for key in ("S", "D", "I")) / totals[model][prefix + "_N"]
            if not math.isclose(cer, float(row[prefix + "_CER"])):
                raise ValueError("Summary CER differs")
    old_d0 = {row["region_id"]: row for row in read_csv(
        ROOT / "outputs/ocr_hist25_comparison/predictions.csv") if row["model"] == "ocr_d0_hist25"}
    if any(row["prediction"] != old_d0[region]["prediction"]
           for region, row in by_model["ocr_d0_hist25"].items()):
        raise ValueError("Repeated D0 predictions differ")
    comparisons = []
    for baseline in ("ocr_control_b3_common", "ocr_b2_b3_common", "ocr_d0_hist25"):
        for prefix in ("strict", "no_space"):
            differences = []
            for region, row in by_model["ocr_b3s_common"].items():
                other = by_model[baseline][region]
                differences.append(sum(int(row[prefix+"_"+key])-int(other[prefix+"_"+key]) for key in ("S", "D", "I")))
            denominator = totals[baseline][prefix + "_N"]
            comparisons.append({"baseline": baseline, "metric": prefix,
                                "b3_minus_baseline_errors": sum(differences),
                                "CER_difference_percentage_points": sum(differences)/denominator*100,
                                "b3_fewer_error_regions": sum(value < 0 for value in differences),
                                "b3_more_error_regions": sum(value > 0 for value in differences),
                                "tied_regions": sum(value == 0 for value in differences)})
    write_csv(directory / "training_verification.csv", training, list(training[0]))
    write_csv(directory / "paired_comparison.csv", comparisons, list(comparisons[0]))
    report = {"verified": True, "training": training, "comparisons": comparisons,
              "predictions_verified": len(predictions), "reference_manifest_sha256": digest(manifest),
              "repeated_D0_predictions_identical": True,
              "evidence_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in (
                  OUTPUT / "protocol.json", directory / "summary.csv", directory / "predictions.csv",
                  directory / "evaluation_config.json")},
              "conclusion": "B3-S has higher CER than matched control and B2 on both metrics in this single-seed development experiment.",
              "limitations": ["No statistical or cross-writer superiority claim.",
                              "AMP-skipped update counts can differ despite equal update-attempt budgets.",
                              "Pixel diversity is not character-preserving style diversity."]}
    (directory / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"training": training, "comparisons": comparisons}, indent=2))


if __name__ == "__main__":
    main()
