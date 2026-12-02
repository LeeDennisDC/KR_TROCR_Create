"""Prepare reviewed-source Hangul outside the old GAN label inventory; crops only."""

import json
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image

from src.ocr.prepare_historical_glyphs import (
    ROOT, DIRECTORY, approved_sources as original_sources, propose_boundaries,
    contact_sheets, line_sheet, sha, write_csv, write_json,
)

OUTPUT = ROOT/'data/historical/glyph_candidates_expanded'


def expanded_scope(sources, old_labels):
    return Counter(c for row in sources for c in unicodedata.normalize('NFC',row['label']).strip()
                   if '\uac00'<=c<='\ud7a3' and c not in old_labels)


def prepare():
    if OUTPUT.exists():
        raise FileExistsError('Preserve existing expanded candidates')
    sources,old_labels = original_sources()
    scope = expanded_scope(sources,old_labels)
    if len(scope)!=221 or sum(scope.values())!=773:
        raise ValueError('Approved training-only character scope changed')
    OUTPUT.mkdir(parents=True)
    images = OUTPUT/'images';images.mkdir()
    overlays = OUTPUT/'line_alignment';overlays.mkdir()
    candidates,alignments,failures,unavailable = [],[],[],[]
    for source in sources:
        line_id = Path(source['image_path']).stem
        with Image.open(ROOT/source['image_path']) as original:
            original = original.convert('RGB')
            try:
                tokens,metrics = propose_boundaries(original,source['label'])
            except ValueError as exc:
                failures.append(dict(line_id=line_id,reason=str(exc)))
                continue
            for token in tokens:
                if token['char'] not in scope:
                    continue
                candidate_id = f'{line_id}_c{token["text_index"]+1:02d}'
                if token['bbox'] is None:
                    unavailable.append(dict(candidate_id=candidate_id,character=token['char'],reason='No ink bounding box'))
                    continue
                path = images/(candidate_id+'.png')
                original.crop(token['bbox']).save(path)
                candidates.append(dict(candidate_id=candidate_id,image_path=path.relative_to(ROOT).as_posix(),
                    model='historical_glyph_expanded_candidate',character=token['char'],decision='미검수',review_note='',
                    file_sha256=sha(path),source_line_path=source['image_path'],source_line_sha256=source['file_sha256'],
                    source_line_text=source['label'],source_page=line_id.split('_line')[0],text_index=token['text_index'],
                    bbox=json.dumps(token['bbox']),segmentation_cost=metrics['normalized_cost'],
                    label_provenance='Transcript-guided positional hypothesis; requires visual verification',review_source='pending'))
            line_sheet(original,source['label'],tokens,overlays/(line_id+'.png'))
            alignments.append(dict(line_id=line_id,source=source,**metrics,tokens=tokens))
    contact_sheets(candidates,OUTPUT/'contact_sheets')
    write_csv(OUTPUT/'review.csv',candidates)
    write_json(OUTPUT/'alignment.json',dict(rows=alignments,failures=failures,unavailable=unavailable))
    write_json(OUTPUT/'preparation.json',dict(scope='Candidates outside original GAN labels; training-only; not GAN inputs.',
        training_lines=len(sources),eligible_positions=773,eligible_classes=221,eligible_character_counts=dict(scope),
        original_GAN_labels=sorted(old_labels),candidates=len(candidates),characters=len({r['character'] for r in candidates}),
        source_manifest_sha256=sha(DIRECTORY/'no_gan.csv'),validation_manifest_sha256=sha(DIRECTORY/'validation.csv'),
        evaluation_manifest_sha256=sha(DIRECTORY/'evaluation.csv'),segmentation_code_sha256=sha(ROOT/'src/ocr/prepare_historical_glyphs.py'),
        preparation_code_sha256=sha(Path(__file__)),failures=failures,unavailable=unavailable,
        source_images={r['image_path']:r['file_sha256'] for r in sources},
        candidate_images={r['image_path']:r['file_sha256'] for r in candidates},copied_to_input=0,training_executed=False))
    print(json.dumps(dict(lines=len(sources),positions=773,candidates=len(candidates),classes=len({r['character'] for r in candidates}),
                         failures=failures,unavailable=unavailable),ensure_ascii=False),flush=True)


if __name__=='__main__':
    prepare()
