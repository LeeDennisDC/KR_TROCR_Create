"""Prepare fixed, visually annotated line ROIs from two reviewed diary pages.

These are development recognition ROIs, NOT automatic text detection results.
Coordinates use the original 1650x2334 page; no OCR output informed selection.
"""

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PAGES = {
    "1957년(중학교 2학년)_1월2월-02.png": {
        1: (75, 60, 1060, 195), 2: (75, 195, 1400, 300),
        3: (575, 325, 1605, 405), 4: (575, 405, 1605, 493),
        5: (575, 493, 1605, 575), 6: (570, 575, 1610, 652),
        7: (570, 652, 1610, 732), 9: (75, 770, 1350, 885),
        10: (740, 905, 1610, 990), 11: (780, 985, 1610, 1070),
        12: (780, 1060, 1610, 1155), 13: (780, 1145, 1610, 1242),
        14: (790, 1235, 1610, 1325), 15: (840, 1320, 1610, 1410),
        16: (840, 1405, 1610, 1495), 17: (880, 1485, 1610, 1580),
        18: (840, 1575, 1610, 1665), 19: (840, 1645, 1610, 1740),
        20: (735, 1725, 1610, 1815), 21: (75, 1800, 1610, 1895),
        22: (75, 1890, 1610, 1980), 23: (75, 1975, 1610, 2070),
        24: (75, 2060, 1610, 2158), 25: (75, 2150, 850, 2265),
    },
    "1957-2-_1-2-11_png.jpg": {
        1: (155, 145, 1310, 300), 2: (520, 290, 1575, 380),
        3: (520, 375, 1575, 470), 4: (520, 465, 1575, 560),
        5: (520, 555, 1575, 653), 6: (520, 645, 1575, 738),
        7: (520, 730, 1575, 815), 8: (520, 810, 1575, 895),
        9: (105, 870, 1575, 965), 10: (105, 955, 1575, 1048),
        11: (105, 1040, 1575, 1135), 12: (105, 1125, 1575, 1220),
        13: (105, 1210, 1575, 1315), 15: (155, 1370, 1575, 1520),
        16: (390, 1515, 1575, 1615), 17: (390, 1605, 1575, 1705),
        18: (390, 1700, 1575, 1795), 19: (390, 1785, 1575, 1890),
        20: (390, 1880, 1575, 1980), 21: (390, 1970, 1575, 2075),
        22: (390, 2070, 1575, 2190),
    },
}


def excluded(text):
    return "[판독불가]" in text or not text.strip()


def main():
    destination = ROOT / "data/evaluation/recognition_rois"
    destination.mkdir(parents=True, exist_ok=True)
    rows, omissions, provenance = [], [], []
    for page_index, (name, boxes) in enumerate(PAGES.items(), 1):
        page_path = ROOT / "data/evaluation/images" / name
        label_path = ROOT / "data/evaluation/labels" / (Path(name).stem + ".txt")
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
        provenance.append({"image": page_path.relative_to(ROOT).as_posix(),
                           "image_sha256": hashlib.sha256(page_path.read_bytes()).hexdigest(),
                           "label": label_path.relative_to(ROOT).as_posix(),
                           "label_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest()})
        page = Image.open(page_path).convert("RGB")
        if page.size != (1650, 2334):
            raise ValueError("Annotation coordinates require original image dimensions")
        crops = []
        overlay = page.copy()
        draw = ImageDraw.Draw(overlay)
        for line_number, box in boxes.items():
            text = lines[line_number - 1].strip()
            region_id = f"page{page_index:02d}_line{line_number:02d}"
            if excluded(text):
                omissions.append({"region_id": region_id, "page": name,
                                  "line_number": line_number, "text": text,
                                  "reason": "Entire ROI excluded: unreadable marker"})
                continue
            path = destination / (region_id + ".png")
            crop = page.crop(box)
            crop.save(path)
            row = {"region_id": region_id, "image_path": path.relative_to(ROOT).as_posix(),
                   "page": name, "label_line": line_number, "text": text,
                   "bbox": json.dumps(box), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            rows.append(row)
            crops.append((region_id, crop, text))
            draw.rectangle(box, outline="red", width=3)
            draw.text((box[0], max(0, box[1] - 18)), region_id, fill="red")
        overlay.save(destination / f"page{page_index:02d}_roi_overlay.png")
        # Diagnostic contact sheet: original pixels are not altered for inference.
        sheet = Image.new("RGB", (1200, len(crops) * 150), "#eeeeee")
        painter = ImageDraw.Draw(sheet)
        font = ImageFont.truetype(str(ROOT / "assets/fonts/GowunBatang-Regular.ttf"), 17)
        for index, (region_id, crop, text) in enumerate(crops):
            preview = crop.copy()
            preview.thumbnail((1180, 100))
            painter.text((10, index * 150 + 2), region_id + " | " + text, font=font, fill="black")
            sheet.paste(preview, (10, index * 150 + 36))
        sheet.save(destination / f"page{page_index:02d}_roi_sheet.png")
    with (destination / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "excluded.json").write_text(json.dumps(omissions, ensure_ascii=False, indent=2), encoding="utf-8")
    (destination / "provenance.json").write_text(json.dumps({"pages": provenance,
        "annotation": "Fixed manual visual line boxes; development evaluation, not automatic detection",
        "exclusion": "Entire line ROI containing [판독불가]; no string-only deletion",
        "included": len(rows), "excluded": len(omissions)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evaluation ROIs: included={len(rows)} excluded={len(omissions)}")


if __name__ == "__main__":
    main()
