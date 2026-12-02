"""Render diagnostic sheets for visual verification, without changing crops."""

from PIL import Image, ImageDraw, ImageFont

from src.ocr.historical_data import ROOT, PAGE_IDS, load


def main():
    data = load()
    destination = ROOT / "outputs/historical_visual_review"
    destination.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)
    for page in PAGE_IDS:
        rows = [r for r in data["rows"] if r["id"][4:6] == page and r["status"] == "approved"]
        for start in range(0, len(rows), 8):
            chunk = rows[start:start + 8]
            sheet = Image.new("RGB", (1200, len(chunk) * 165), "#eeeeee")
            draw = ImageDraw.Draw(sheet)
            for index, row in enumerate(chunk):
                with Image.open(ROOT / row["page"]) as image:
                    crop = image.crop(row["bbox"])
                crop.thumbnail((1150, 110))
                sheet.paste(crop, (10, index * 165 + 45))
                draw.text((10, index * 165 + 2), row["id"] + " : " + row["label"], font=font, fill="black")
            sheet.save(destination / f"checked{page}_{start}.png")


if __name__ == "__main__":
    main()
