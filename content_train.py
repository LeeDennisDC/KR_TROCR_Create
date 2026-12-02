"""B3-C fixed-update OCR pilot; only the generated-input allowlist differs."""

import argparse
import csv
import hashlib
import json
import random
import unicodedata
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.ocr.source_sampling import SourceQuotaBatchSampler

ROOT = Path(__file__).resolve().parents[2]


def encode_label(tokenizer, text, max_length):
    ids = tokenizer(unicodedata.normalize("NFD", text), add_special_tokens=False)["input_ids"]
    if not ids or tokenizer.unk_token_id in ids:
        raise ValueError(f"Tokenizer cannot represent label: {text!r}")
    ids = ids + [tokenizer.sep_token_id]
    if len(ids) > max_length:
        raise ValueError(f"Label would be truncated: {text!r}")
    return ids + [-100] * (max_length - len(ids))


class GlyphDataset(Dataset):
    def __init__(self, manifest, processor, max_length=16, include_source=False):
        self.processor = processor
        self.include_source = include_source
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            self.rows = list(csv.DictReader(file))
        if not self.rows:
            raise ValueError("Empty training manifest")
        allowed = [ROOT / "data/input", *(ROOT / "data/generated" / model
                   for model in ("b3c_control_clean", "b3c_b2_clean", "b3c_content_clean"))]
        self.labels = []
        historical_root = (ROOT / "data/historical/lines").resolve()
        historical_approved = None
        for row in self.rows:
            path = (ROOT / row["image_path"]).resolve()
            if path.is_relative_to(historical_root):
                if historical_approved is None:
                    from src.ocr.historical_data import approved_training_rows
                    historical_approved = approved_training_rows(with_sources=True)
                if historical_approved.get(path) != (row["label"], row.get("selection_source")):
                    raise ValueError("Historical label/crop is not currently approved: " + str(path))
            elif not any(path.is_relative_to(directory.resolve()) for directory in allowed):
                raise ValueError("Only input/selected generated images are permitted: " + str(path))
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
                raise ValueError("Training image changed; rebuild manifest: " + str(path))
            self.labels.append(torch.tensor(encode_label(processor.tokenizer, row["label"], max_length)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(ROOT / self.rows[index]["image_path"]) as image:
            pixels = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values[0]
        result = {"pixel_values": pixels, "labels": self.labels[index]}
        if self.include_source:
            result["is_historical"] = torch.tensor(self.rows[index]["source"] == "historical")
        return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/ko_trocr")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.00002)
    parser.add_argument("--max-label-length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=4060)
    parser.add_argument("--historical-fraction", type=float, default=None,
                        help="Exact fraction of images per accumulated update; default uniform shuffle")
    parser.add_argument("--train-encoder", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if min(args.max_steps, args.batch_size, args.gradient_accumulation, args.max_label_length) < 1 or args.learning_rate <= 0:
        parser.error("Training counts and learning rate must be positive")
    return args


def main():
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new --output-dir; existing checkpoints will not be replaced")
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate the correct venv; use --cpu only deliberately.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu" if args.cpu else "cuda")
    processor = TrOCRProcessor.from_pretrained(args.model_dir, local_files_only=True)
    dataset = GlyphDataset(args.train_manifest, processor, args.max_label_length, include_source=True)
    if args.historical_fraction is None:
        sampling = {"kind": "uniform_shuffle"}
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    else:
        sampler = SourceQuotaBatchSampler(dataset.rows, args.batch_size, args.gradient_accumulation,
                                          args.max_steps, args.historical_fraction, args.seed)
        sampling = sampler.audit()
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed))
    model = VisionEncoderDecoderModel.from_pretrained(args.model_dir, local_files_only=True).float().to(device)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.generation_config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    model.decoder.config.use_cache = False
    if not args.train_encoder:
        model.encoder.requires_grad_(False)
    model.decoder.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "images": len(dataset), "torch": torch.__version__, "device": str(device),
              "manifest_sha256": hashlib.sha256(args.train_manifest.read_bytes()).hexdigest(),
              "effective_batch_target": args.batch_size * args.gradient_accumulation,
              "sampling": sampling,
              "label_normalization": "Unicode NFD (jamo); normalize decoded text to NFC",
              "evaluation": "No validation/test evaluation. Training loss is not OCR accuracy."}
    (args.output_dir / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Device={device}; images={len(dataset)}; train_encoder={args.train_encoder}", flush=True)
    iterator = iter(loader)
    model.train()
    if not args.train_encoder:
        model.encoder.eval()
    with (args.output_dir / "training_loss.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["update_attempt", "mean_train_loss", "optimizer_step_skipped",
                         "historical_samples", "glyph_samples"])
        for step in range(1, args.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            historical_samples, total_samples = 0, 0
            for _ in range(args.gradient_accumulation):
                try:
                    batch = next(iterator)
                except StopIteration:
                    if args.historical_fraction is not None:
                        raise RuntimeError("Source quota schedule ended before all updates")
                    iterator = iter(loader)
                    batch = next(iterator)
                historical_samples += int(batch.pop("is_historical").sum().item())
                total_samples += batch["pixel_values"].shape[0]
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss; stop and inspect settings")
                loss_sum += loss.item()
                scaler.scale(loss / args.gradient_accumulation).backward()
            if args.historical_fraction is not None and (
                    historical_samples != sampling["historical_per_update"]
                    or total_samples != sampling["effective_batch"]):
                raise RuntimeError("Observed batch sources differ from the frozen sampling quota")
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < old_scale
            average = loss_sum / args.gradient_accumulation
            writer.writerow([step, average, int(skipped), historical_samples, total_samples - historical_samples])
            file.flush()
            if step == 1 or step % 10 == 0:
                print(f"Step {step}/{args.max_steps} | train_loss={average:.4f} | skipped={skipped}", flush=True)
    # Final, fixed-budget model; no best-model selection using test pages.
    model.decoder.config.use_cache = True
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Saved OCR model: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
