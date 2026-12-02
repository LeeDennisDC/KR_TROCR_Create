"""Build explicit original/selected-generated OCR manifests, never test pages."""

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from src.gan.review_store import ReviewStore

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("b0_baseline", "b2_control", "b2_scheduled")
FIELDS = ["image_path", "label", "source", "selection_source", "file_sha256"]


def source_of(note):
    return "ocr_auto" if note.startswith("[자동통과]") else "human"


def matched_pair(control, improved, seed=4060):
    """Return equally many approved glyphs per character in both conditions."""
    output = [[], []]
    for label in sorted(set(control) | set(improved)):
        quota = min(len(control.get(label, [])), len(improved.get(label, [])))
        for index, group in enumerate((control, improved)):
            candidates = sorted(group.get(label, []), key=lambda r: r["image_path"])
            rng = random.Random(f"{seed}:{label}:{index}")
            rng.shuffle(candidates)
            output[index].extend(candidates[:quota])
    return output


def main():
    output = ROOT / "data/manifests/ocr"
    output.mkdir(parents=True, exist_ok=True)
    originals = []
    for path in sorted((ROOT / "data/input").glob("*/*")):
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"} and len(path.parent.name) == 1:
            originals.append(dict(image_path=path.relative_to(ROOT).as_posix(), label=path.parent.name,
                                  source="input", selection_source="input",
                                  file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if not originals:
        raise ValueError("No original training images")
    store = ReviewStore(ROOT / "data/review/gan_quality/review.csv")
    if any(r["decision"] == "미검수" for r in store.rows):
        raise ValueError("Finalize the review before building training manifests")
    groups = {model: {} for model in MODELS}
    for row in store.rows:
        if row["decision"] != "사용" or row["model"] not in MODELS:
            continue
        path = (ROOT / row["image_path"]).resolve()
        expected_root = (ROOT / "data/generated" / row["model"]).resolve()
        if not path.is_relative_to(expected_root):
            raise ValueError("Unexpected training path: " + str(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["file_sha256"]:
            raise ValueError("Image changed after review: " + str(path))
        if row["character"] not in {r["label"] for r in originals}:
            raise ValueError("Unknown character")
        record = dict(image_path=row["image_path"], label=row["character"], source=row["model"],
                      selection_source=source_of(row["review_note"]), file_sha256=digest)
        groups[row["model"]].setdefault(row["character"], []).append(record)
    control, improved = matched_pair(groups["b2_control"], groups["b2_scheduled"])
    datasets = {"d0_original": originals,
                "d1_b0_full": originals + [r for g in groups["b0_baseline"].values() for r in g],
                "d1_control_matched": originals + control,
                "d2_b2_matched": originals + improved}
    report = {}
    for name, rows in datasets.items():
        path = output / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        report[name] = {"images": len(rows), "characters": len({r['label'] for r in rows}),
                        "sources": dict(Counter(r["source"] for r in rows)),
                        "selection_sources": dict(Counter(r["selection_source"] for r in rows)),
                        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    labels = sorted({r["label"] for r in originals})
    with (output / "matched_counts.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "available_control", "available_b2", "matched_per_condition"])
        for label in labels:
            a, b = len(groups["b2_control"].get(label, [])), len(groups["b2_scheduled"].get(label, []))
            writer.writerow([label, a, b, min(a, b)])
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
