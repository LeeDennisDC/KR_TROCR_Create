"""Compare frozen OCR models on identical annotated development ROIs."""

import argparse
import csv
import hashlib
import html
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("ko_trocr", "ocr_d0", "ocr_control", "ocr_b2")
AVAILABLE_MODELS = MODELS + ("ocr_d0_historical", "ocr_control_historical", "ocr_b2_historical",
                            "ocr_d0_hist25", "ocr_control_hist25", "ocr_b2_hist25",
                            "ocr_control_b3_common", "ocr_b2_b3_common", "ocr_b3s_common")


def write_report(directory, predictions, summary, manifest_rows):
    pages = ['<!doctype html><html lang="ko"><meta charset="utf-8"><title>OCR 예비 비교</title>',
             '<style>body{font-family:Malgun Gothic,sans-serif;margin:30px;line-height:1.6}',
             'table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}',
             'img{max-width:100%;height:auto}section{margin-top:30px;border-top:2px solid #ddd}',
             '.warn{background:#fff3cd;padding:16px}</style><h1>OCR 개발용 줄 영역 비교</h1>',
             '<p class="warn">2페이지의 수동 지정 줄 영역 평가입니다. 전체 페이지 자동 검출 성능이나 최종 논문 시험 성능이 아닙니다. ',
             '[판독불가] 포함 줄 6개는 입력과 점수에서 제외했습니다. 참조 전사·영역 경계의 최종 검수는 별도입니다.</p>',
             '<table><tr><th>모델</th><th>CER (공백 포함)</th><th>CER (공백 제외)</th></tr>']
    for result in summary:
        pages.append(f'<tr><td>{html.escape(result["model"])}</td><td>{float(result["strict_CER"]):.2%}</td><td>{float(result["no_space_CER"]):.2%}</td></tr>')
    pages.append('</table><p>CER은 낮을수록 좋습니다. 점수는 줄별 오류 수 합계 / 정답 문자 수 합계입니다.</p>')
    outputs = {(r["model"], r["region_id"]): r for r in predictions}
    for row in manifest_rows:
        if not any(region == row["region_id"] for _, region in outputs):
            continue
        relative = Path(os.path.relpath(ROOT / row["image_path"], directory)).as_posix()
        pages.append(f'<section><h2>{html.escape(row["region_id"])}</h2><p>{html.escape(row["page"])}</p><img src="{html.escape(relative, quote=True)}"><p><strong>참조 정답:</strong> {html.escape(row["text"])}</p><table>')
        for model in [result["model"] for result in summary]:
            prediction = outputs[(model, row["region_id"])]
            pages.append(f'<tr><th>{html.escape(model)}</th><td>{html.escape(prediction["prediction"])}</td><td>공백 제외 CER {float(prediction["no_space_CER"]):.2%}</td></tr>')
        pages.append('</table></section>')
    pages.append('</html>')
    (directory / "comparison.html").write_text("\n".join(pages), encoding="utf-8")


def normalize(text, ignore_space=False):
    text = unicodedata.normalize("NFC", text)
    return "".join(text.split()) if ignore_space else re.sub(r"\s+", " ", text).strip()


def edit_counts(reference, prediction):
    """Return deterministic minimum-edit S/D/I counts at Unicode codepoint level."""
    previous = [(index, 0, 0, index) for index in range(len(prediction) + 1)]
    for i, expected in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(prediction, 1):
            diagonal = previous[j - 1]
            if expected == actual:
                current.append(diagonal)
            else:
                deletion, insertion = previous[j], current[j - 1]
                options = [(diagonal[0] + 1, diagonal[1] + 1, diagonal[2], diagonal[3]),
                           (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3]),
                           (insertion[0] + 1, insertion[1], insertion[2], insertion[3] + 1)]
                current.append(min(options, key=lambda value: value[0]))
        previous = current
    return previous[-1][1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/evaluation/recognition_rois/manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/ocr_pilot_comparison")
    parser.add_argument("--models", nargs="+", choices=AVAILABLE_MODELS, default=list(MODELS))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new output directory; prior evaluation results are preserved")
    with args.manifest.open(encoding="utf-8-sig", newline="") as file:
        all_rows = list(csv.DictReader(file))
    rows = [r for r in all_rows if "[판독불가]" not in r["text"] and normalize(r["text"])]
    if not rows:
        raise ValueError("No evaluable regions")
    for row in rows:
        path = (ROOT / row["image_path"]).resolve()
        if not path.is_relative_to((ROOT / "data/evaluation").resolve()):
            raise ValueError("Evaluation requires evaluation-only images")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Evaluation image changed: " + str(path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions, summary = [], []
    for name in args.models:
        processor = TrOCRProcessor.from_pretrained(ROOT / "models" / name, local_files_only=True)
        model = VisionEncoderDecoderModel.from_pretrained(ROOT / "models" / name, local_files_only=True)
        model.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32).eval()
        model.generation_config.max_length = None
        totals = defaultdict(int)
        directory = args.output_dir / name
        directory.mkdir()
        page_outputs = defaultdict(list)
        for index, row in enumerate(rows, 1):
            with Image.open(ROOT / row["image_path"]) as image:
                pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values.to(
                    device=device, dtype=next(model.parameters()).dtype)
            with torch.inference_mode():
                tokens = model.generate(pixels, max_new_tokens=args.max_new_tokens,
                                        do_sample=False, num_beams=1)
            prediction = unicodedata.normalize("NFC", processor.batch_decode(tokens, skip_special_tokens=True)[0])
            truncated = tokens[0, -1].item() != model.generation_config.eos_token_id
            (directory / f"{row['region_id']}.txt").write_text(prediction, encoding="utf-8")
            page_outputs[row["page"]].append(prediction)
            record = {"model": name, "region_id": row["region_id"], "page": row["page"],
                      "reference": row["text"], "prediction": prediction, "truncated": truncated}
            for prefix, no_space in (("strict", False), ("no_space", True)):
                reference = normalize(row["text"], no_space)
                predicted = normalize(prediction, no_space)
                s, d, i = edit_counts(reference, predicted)
                record.update({prefix + "_S": s, prefix + "_D": d, prefix + "_I": i,
                               prefix + "_N": len(reference), prefix + "_CER": (s + d + i) / len(reference)})
                for kind, count in (("S", s), ("D", d), ("I", i), ("N", len(reference))):
                    totals[prefix + "_" + kind] += count
            predictions.append(record)
            totals["exact_match"] += normalize(row["text"]) == normalize(prediction)
            totals["truncated"] += truncated
            if index % 10 == 0 or index == len(rows):
                print(f"{name}: {index}/{len(rows)}", flush=True)
        for page, outputs in page_outputs.items():
            (directory / (Path(page).stem + "_roi_output.txt")).write_text("\n".join(outputs), encoding="utf-8")
        result = {"model": name, "regions": len(rows), "exact_match_regions": totals["exact_match"],
                  "truncated_regions": totals["truncated"]}
        for prefix in ("strict", "no_space"):
            result[prefix + "_CER"] = sum(totals[prefix + "_" + k] for k in ("S", "D", "I")) / totals[prefix + "_N"]
            result.update({prefix + "_" + k: totals[prefix + "_" + k] for k in ("S", "D", "I", "N")})
        summary.append(result)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    for name, records in (("predictions.csv", predictions), ("summary.csv", summary)):
        with (args.output_dir / name).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    configuration = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                     "device": device, "models": args.models, "max_new_tokens": args.max_new_tokens,
                     "ignored_manifest_rows": len(all_rows) - len(rows),
                     "metric": "NFC; strict collapses whitespace, no_space removes whitespace; punctuation retained; micro CER",
                     "scope": "2-page development recognition ROI pilot, not automatic detection/full-page OCR benchmark"}
    (args.output_dir / "evaluation_config.json").write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    write_report(args.output_dir, predictions, summary, rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
