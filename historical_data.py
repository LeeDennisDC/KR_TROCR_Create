"""Prepare and review historical line candidates, keeping evaluation pages out.

Boxes below are provisional manual layout annotations, not text detection.
Every retained crop and transcript requires visual review before training.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data/historical"
STORE = WORK / "review.json"
PAGE_IDS = ("03", "04", "05", "10", "12", "13", "31", "32", "33", "34")

# (first/last transcript line, top, row height, left, right).
# Initial guesses deliberately remain pending; the reviewer can redraw any box.
LAYOUTS = {
    "03": [(2, 4, 210, 80, 640, 1605), (5, 7, 445, 85, 160, 1605),
           (10, 12, 885, 85, 870, 1605), (13, 16, 1150, 85, 735, 1605),
           (17, 18, 1470, 90, 160, 1605), (21, 26, 1745, 85, 620, 1605),
           (27, 27, 2245, 80, 620, 1150)],
    "04": [(2, 5, 280, 75, 670, 1605), (6, 6, 575, 85, 580, 1605),
           (7, 8, 650, 80, 170, 1605), (11, 16, 905, 82, 650, 1605),
           (17, 20, 1400, 88, 650, 1605), (23, 25, 1980, 85, 630, 1605)],
    "05": [(1, 8, 165, 86, 105, 1575), (11, 16, 925, 86, 640, 1575),
           (17, 18, 1430, 85, 440, 1575), (19, 23, 1600, 90, 105, 1575)],
    "10": [(2, 10, 310, 82, 550, 1605), (11, 15, 1070, 85, 110, 1605),
           (16, 17, 1500, 90, 110, 1605), (18, 25, 1665, 75, 110, 650)],
    "12": [(1, 10, 155, 86, 120, 1560), (13, 17, 1115, 87, 600, 1560),
           (20, 25, 1750, 92, 405, 1560)],
    "13": [(2, 10, 265, 82, 620, 1605), (11, 16, 1000, 88, 120, 1605),
           (19, 25, 1615, 86, 640, 1605)],
    "31": [(2, 7, 260, 82, 500, 1605), (8, 14, 750, 85, 110, 1605),
           (17, 25, 1395, 90, 790, 1605)],
    "32": [(1, 5, 150, 86, 120, 1540), (8, 13, 700, 90, 570, 1540),
           (14, 20, 1235, 88, 120, 1540), (23, 26, 1955, 90, 120, 1540)],
    "33": [(1, 7, 145, 84, 640, 1605), (8, 12, 730, 86, 100, 1605),
           (16, 20, 1375, 85, 640, 1605), (21, 25, 1795, 85, 100, 1605)],
    "34": [(1, 12, 140, 86, 120, 1605), (16, 21, 1400, 82, 700, 1605),
           (22, 25, 1890, 88, 120, 1605)],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usable(text):
    return bool(text.strip()) and not any(marker in text for marker in ("[판독불가]", "[확인"))


def save(data):
    WORK.mkdir(parents=True, exist_ok=True)
    temporary = STORE.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(STORE)


def prepare():
    if STORE.exists():
        raise FileExistsError("기존 검수 기록이 있습니다. --review로 이어서 진행하세요.")
    rows, pages, omitted = [], [], []
    for number in PAGE_IDS:
        matches = list((ROOT / "data/evaluation/images").glob(f"*-{number}.png"))
        if len(matches) != 1:
            raise ValueError(f"페이지 {number}: 원본 PNG가 정확히 한 개여야 합니다.")
        page = matches[0]
        label = ROOT / "data/evaluation/labels" / (page.stem + ".txt")
        lines = label.read_text(encoding="utf-8-sig").splitlines()
        with Image.open(page) as image:
            if image.size != (1650, 2334):
                raise ValueError("원본 크기가 바뀌어 초기 좌표를 사용할 수 없습니다.")
        pages.append({"path": page.relative_to(ROOT).as_posix(), "sha256": digest(page),
                      "draft_path": label.relative_to(ROOT).as_posix(), "draft_sha256": digest(label)})
        for first, last, top, height, left, right in LAYOUTS[number]:
            for line in range(first, last + 1):
                text = lines[line - 1].strip()
                if not usable(text):
                    omitted.append({"page": number, "line": line, "reason": "unreadable_or_empty"})
                    continue
                y = top + (line - first) * height
                rows.append({"id": f"page{number}_line{line:02d}",
                             "page": page.relative_to(ROOT).as_posix(), "line": line,
                             "bbox": [left, y, right, min(2334, y + height)],
                             "draft": text, "label": text, "status": "pending"})
    data = {"schema": 1, "note": "Draft boxes and labels; human approval required.",
            "held_out_page_ids": ["02", "11"], "pages": pages, "omitted": omitted, "rows": rows}
    save(data)
    candidates = WORK / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    for row in rows:
        with Image.open(ROOT / row["page"]) as image:
            image.crop(row["bbox"]).save(candidates / (row["id"] + ".png"))
    print(f"학습 후보: {len(rows)}줄 / 판독불가 제외: {len(omitted)}줄")


def load():
    data = json.loads(STORE.read_text(encoding="utf-8"))
    allowed_pages = {p["path"] for p in data["pages"]}
    for page in data["pages"]:
        path = (ROOT / page["path"]).resolve()
        if (path.parent != (ROOT / "data/evaluation/images").resolve()
                or path.suffix.lower() != ".png" or path.stem[-2:] not in PAGE_IDS):
            raise ValueError("평가 페이지/외부 경로가 학습 후보에 섞였습니다.")
        if digest(path) != page["sha256"]:
            raise ValueError("원본 이미지가 변경되었습니다: " + str(path))
    for row in data["rows"]:
        if row["page"] not in allowed_pages:
            raise ValueError("알 수 없는 페이지")
        x1, y1, x2, y2 = row["bbox"]
        if not (0 <= x1 < x2 <= 1650 and 0 <= y1 < y2 <= 2334):
            raise ValueError("잘못된 영역 좌표: " + row["id"])
    return data


def export():
    data = load()
    destination = WORK / "lines"
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in data["rows"]:
        path = destination / (row["id"] + ".png")
        if path.resolve().parent != destination.resolve():
            raise ValueError("잘못된 영역 ID")
        if row["status"] != "approved":
            # These files are derived crops, not originals. Remove stale exports
            # when an earlier acceptance is changed back to pending/excluded.
            path.unlink(missing_ok=True)
            continue
        if not usable(row["label"]):
            raise ValueError("승인한 정답이 비었거나 판독불가 표시가 있습니다.")
        with Image.open(ROOT / row["page"]) as image:
            image.convert("RGB").crop(row["bbox"]).save(path)
        rows.append({"image_path": path.relative_to(ROOT).as_posix(), "label": row["label"],
                     "source": "historical", "selection_source": selection_source(row),
                     "file_sha256": digest(path)})
    path = ROOT / "data/manifests/ocr/historical_approved.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "source", "selection_source", "file_sha256"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"승인 {len(rows)}줄만 저장: {path}")
    return rows


def selection_source(row):
    return ("agent_visual_reviewed_line" if row.get("review_origin") == "agent_visual"
            else "human_reviewed_line")


def approved_training_rows(with_sources=False):
    """Recheck approval and current crop pixels when a training manifest is loaded."""
    data = load()
    approved = {}
    for row in data["rows"]:
        if row["status"] != "approved" or not usable(row["label"]):
            continue
        path = (WORK / "lines" / (row["id"] + ".png")).resolve()
        with Image.open(ROOT / row["page"]) as page:
            expected = page.convert("RGB").crop(row["bbox"])
        with Image.open(path) as image:
            if image.size != expected.size or image.convert("RGB").tobytes() != expected.tobytes():
                raise ValueError("검수 영역이 바뀌었습니다. 학습 목록을 다시 저장하세요.")
        approved[path] = (row["label"], selection_source(row)) if with_sources else row["label"]
    return approved


def review(include_completed=False):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import ImageTk

    data = load()
    rows = [row for row in data["rows"] if include_completed or row["status"] == "pending"]
    if not rows:
        print("남은 확인 항목이 없습니다. --review-all로 전체 판정을 볼 수 있습니다.")
        return
    app = tk.Tk()
    app.title("실제 문헌 줄 검수 — 원본에서 드래그하여 영역 수정")
    left = tk.Frame(app)
    left.pack(side="left", fill="both")
    canvas = tk.Canvas(left, width=561, height=794, bg="white")
    canvas.pack()
    right = tk.Frame(app, padx=12, pady=12)
    right.pack(side="right", fill="both", expand=True)
    status = tk.Label(right, anchor="w", wraplength=630)
    status.pack(fill="x")
    tk.Label(right, text="① 빨간 상자가 한 줄 전체를 담는지 확인하세요.\n틀리면 왼쪽 원본에서 해당 줄을 드래그하세요.", anchor="w").pack(fill="x", pady=12)
    crop_canvas = tk.Canvas(right, width=660, height=170, bg="white")
    crop_canvas.pack(fill="x")
    scrollbar = tk.Scrollbar(right, orient="horizontal", command=crop_canvas.xview)
    scrollbar.pack(fill="x")
    crop_canvas.configure(xscrollcommand=scrollbar.set)
    tk.Label(right, text="② [확인: …] 부분만 사진에 맞게 고치세요. 긴 이미지는 가로로 이동할 수 있습니다.", anchor="w", wraplength=650).pack(fill="x", pady=12)
    text = tk.Text(right, height=5, width=55, font=("맑은 고딕", 15), wrap="word")
    text.pack(fill="x")
    note = tk.Label(right, wraplength=630, anchor="w", justify="left")
    note.pack(pady=10, fill="x")
    state = {"index": next((i for i, r in enumerate(rows) if r["status"] == "pending"), 0)}

    def show():
        row = rows[state["index"]]
        with Image.open(ROOT / row["page"]) as original:
            page = original.convert("RGB")
        state["page"] = page
        state["photo"] = ImageTk.PhotoImage(page.resize((561, 794)))
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=state["photo"])
        canvas.create_rectangle(*[v * .34 for v in row["bbox"]], outline="red", width=2)
        crop = page.crop(row["bbox"])
        crop = crop.resize((round(crop.width * 1.5), round(crop.height * 1.5)))
        if crop.height > 170:
            crop = crop.resize((round(crop.width * 170 / crop.height), 170))
        state["crop"] = ImageTk.PhotoImage(crop)
        crop_canvas.delete("all")
        crop_canvas.create_image(0, 0, anchor="nw", image=state["crop"])
        crop_canvas.configure(scrollregion=(0, 0, crop.width, crop.height))
        crop_canvas.xview_moveto(0)
        text.delete("1.0", "end")
        text.insert("1.0", row["label"])
        text.tag_configure("uncertain", background="#fff0a3", foreground="#9b2500")
        position = "1.0"
        while True:
            start = text.search("[확인", position, stopindex="end")
            if not start:
                break
            end = text.search("]", start, stopindex="end")
            if not end:
                break
            position = end + "+1c"
            text.tag_add("uncertain", start, position)
        state["displayed_label"] = row["label"]
        counts = {s: sum(r["status"] == s for r in data["rows"]) for s in ("approved", "pending", "excluded")}
        status.configure(text=f"{state['index'] + 1}/{len(rows)}  {row['id']}  [{row['status']}]\n전체 사용 {counts['approved']} / 남은 확인 {counts['pending']} / 제외 {counts['excluded']}")
        note.configure(text="확인할 부분: " + row.get("review_note", "줄 영역과 전사를 확인해주세요."))

    def sync():
        row = rows[state["index"]]
        row["label"] = text.get("1.0", "end").strip()
        if row["label"] != state.get("displayed_label"):
            row["status"] = "pending"
            row["review_origin"] = "human_edit_pending"
        save(data)

    def move(delta):
        sync()
        for offset in range(1, len(rows) + 1):
            candidate = (state["index"] + delta * offset) % len(rows)
            if include_completed or rows[candidate]["status"] == "pending":
                state["index"] = candidate
                break
        else:
            export()
            messagebox.showinfo("검수 완료", "확인이 필요한 줄을 모두 처리하고 학습 목록을 저장했습니다.")
            app.destroy()
            return
        show()

    def decide(status_value):
        value = text.get("1.0", "end").strip()
        if status_value == "approved" and not usable(value):
            messagebox.showerror("정답 확인", "[확인: …]를 실제 글씨로 바꿔주세요. 빈 줄이나 [판독불가]가 있는 줄은 제외하세요.")
            return
        rows[state["index"]].update(label=value, status=status_value, review_origin="human",
                                    review_note="사용자 직접 판정")
        state["displayed_label"] = value
        move(1)

    def press(event):
        state["start"] = (event.x, event.y)

    def release(event):
        if "start" not in state:
            return
        x, y = state.pop("start")
        box = [round(min(x, event.x) / .34), round(min(y, event.y) / .34),
               round(max(x, event.x) / .34), round(max(y, event.y) / .34)]
        box = [max(0, min(limit, v)) for v, limit in zip(box, (1650, 2334, 1650, 2334))]
        if box[2] - box[0] < 20 or box[3] - box[1] < 10:
            return
        row = rows[state["index"]]
        row.update(bbox=box, label=text.get("1.0", "end").strip(), status="pending",
                   review_origin="human_edit_pending")
        save(data)
        show()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<ButtonRelease-1>", release)
    def export_current():
        sync()
        messagebox.showinfo("저장", f"{len(export())}줄 저장했습니다.")

    for title, callback in [("수정한 정답으로 사용", lambda: decide("approved")),
                            ("이 줄 제외", lambda: decide("excluded")),
                            ("이전", lambda: move(-1)), ("다음 / 보류", lambda: move(1)),
                            ("승인한 줄만 학습 목록 저장", export_current)]:
        tk.Button(right, text=title, command=callback, height=2).pack(fill="x", pady=3)

    def close():
        sync()
        app.destroy()

    app.protocol("WM_DELETE_WINDOW", close)
    show()
    app.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--review", action="store_true")
    group.add_argument("--review-all", action="store_true")
    group.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.review or args.review_all:
        review(include_completed=args.review_all)
    else:
        export()


if __name__ == "__main__":
    main()
