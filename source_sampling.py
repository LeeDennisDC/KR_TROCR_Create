"""Exact source quotas per accumulated optimizer update, without duplicating files."""

import hashlib
import math
import random

from torch.utils.data import Sampler


class SourceQuotaBatchSampler(Sampler):
    def __init__(self, rows, batch_size, accumulation, updates, fraction, seed):
        if min(batch_size, accumulation, updates) < 1:
            raise ValueError("Sampling counts must be positive")
        if not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("Historical fraction must be between zero and one")
        self.rows = rows
        self.batch_size = batch_size
        self.accumulation = accumulation
        self.updates = updates
        self.seed = seed
        self.effective_batch = batch_size * accumulation
        quota = self.effective_batch * fraction
        if not math.isclose(quota, round(quota), abs_tol=1e-9, rel_tol=0):
            raise ValueError("Historical fraction must give an integer quota per accumulated update")
        self.historical_quota = round(quota)
        if not 0 < self.historical_quota < self.effective_batch:
            raise ValueError("Each accumulated update must contain both sources")
        self.historical = [i for i, row in enumerate(rows) if row["source"] == "historical"]
        self.glyphs = [i for i, row in enumerate(rows) if row["source"] != "historical"]
        if not self.historical or not self.glyphs:
            raise ValueError("Historical and glyph pools must both be nonempty")

    @staticmethod
    def cycle(pool, rng):
        while True:
            shuffled = list(pool)
            rng.shuffle(shuffled)
            yield from shuffled

    def __iter__(self):
        # Independent RNG streams keep historical sample identities and positions
        # identical even when the glyph pools differ in size between conditions.
        historical = self.cycle(self.historical, random.Random(f"{self.seed}:historical"))
        glyphs = self.cycle(self.glyphs, random.Random(f"{self.seed}:glyph"))
        placement = random.Random(f"{self.seed}:placement")
        for _ in range(self.updates):
            group = [next(historical) for _ in range(self.historical_quota)]
            group.extend(next(glyphs) for _ in range(self.effective_batch - self.historical_quota))
            placement.shuffle(group)
            for offset in range(0, self.effective_batch, self.batch_size):
                yield group[offset:offset + self.batch_size]

    def __len__(self):
        return self.updates * self.accumulation

    def audit(self):
        historical_hash = hashlib.sha256()
        glyph_labels_hash = hashlib.sha256()
        counts = {"historical": 0, "glyph": 0}
        sources = {}
        update_count = 0
        for batch_index, batch in enumerate(self):
            for position, index in enumerate(batch):
                row = self.rows[index]
                is_historical = row["source"] == "historical"
                counts["historical" if is_historical else "glyph"] += 1
                sources[row["source"]] = sources.get(row["source"], 0) + 1
                update_count += is_historical
                if is_historical:
                    historical_hash.update(f"{batch_index}:{position}:{row['image_path']}\n".encode("utf-8"))
                else:
                    glyph_labels_hash.update(f"{batch_index}:{position}:{row.get('label', '')}\n".encode("utf-8"))
            if (batch_index + 1) % self.accumulation == 0:
                if update_count != self.historical_quota:
                    raise ValueError("Source quota violated")
                update_count = 0
        return {"kind": "exact_source_quota", "effective_batch": self.effective_batch,
                "historical_per_update": self.historical_quota,
                "glyph_per_update": self.effective_batch - self.historical_quota,
                "updates": self.updates, "planned_presentations": counts,
                "source_presentations": sources,
                "historical_schedule_sha256": historical_hash.hexdigest(),
                "glyph_label_schedule_sha256": glyph_labels_hash.hexdigest(),
                "note": "Presentations count attempted updates, including AMP-skipped updates. Loss is token-averaged within each sample, not globally source-weighted."}
