"""Freeze and verify the user-approved, validation-selected CER20 pilot."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.ocr.evaluate import normalize
from src.ocr.source_sampling import SourceQuotaBatchSampler

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / 'data/manifests/ocr/cer20_v2'
OLD = ROOT / 'data/manifests/ocr/b3c_common'
INITIAL = ROOT / 'models/ko_trocr'
CONDITIONS = ('no_gan', 'control', 'b2', 'b3c')
MODELS = {c:'ocr_cer20_v2_'+c for c in CONDITIONS}
VALIDATION_PAGES = ('page04', 'page31')
SETTINGS = {
    'seed':4060, 'max_steps':1000, 'validation_interval':50,
    'batch_size':1, 'gradient_accumulation':16, 'historical_fraction':0.25,
    'learning_rate':0.00002, 'max_label_length':128, 'train_encoder':True,
    'encoder_last_blocks':2, 'encoder_learning_rate':0.000001,
    'rotation_probability':0.5, 'rotation_degrees':2.0,
    'contrast_probability':0.5, 'contrast_min':0.85, 'contrast_max':1.15,
    'target_no_space_CER':0.20,
}
CODE_FILES = [
    'src/ocr/cer20_v2_protocol.py', 'src/ocr/cer20_v2_train.py',
    'src/ocr/cer20_v2_runtime.py', 'src/ocr/cer20_v2_run.py',
    'src/ocr/cer20_v2_evaluate.py', 'src/ocr/content_train.py',
    'src/ocr/source_sampling.py', 'src/ocr/evaluate.py',
    'src/ocr/historical_data.py', 'OCR_CER20_V2_train.cmd',
]
FIELDS = ['image_path','label','source','selection_source','file_sha256']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    if not rows:
        raise ValueError('Refuse empty CSV: '+str(path))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields or list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def page_id(row):
    match = re.fullmatch(r'(page\d+)_line\d+',Path(row['image_path']).stem)
    if match is None:
        raise ValueError('Historical page ID missing: '+row['image_path'])
    return match[1]


def split_historical(rows):
    train = [r for r in rows if page_id(r) not in VALIDATION_PAGES]
    validation = [r for r in rows if page_id(r) in VALIDATION_PAGES]
    if not train or not validation:
        raise ValueError('Both training and validation pages are required')
    assert_disjoint(train,validation)
    return train,validation


def assert_disjoint(train, validation, evaluation=()):
    groups = [list(train),list(validation),list(evaluation)]
    for i,first in enumerate(groups):
        for second in groups[i+1:]:
            for key in ('image_path','file_sha256'):
                a = {r[key] for r in first};b = {r[key] for r in second}
                if a & b:
                    raise ValueError('Cross-split overlap: '+key)
            # Text identity is checked between the historical training/validation
            # sets, not used to drop hard or repeated evaluation strings.
    histories = [r for r in train if r['source'] == 'historical']
    if {page_id(r) for r in histories} & {page_id(r) for r in validation}:
        raise ValueError('Historical pages overlap')
    if {normalize(r['label'],True) for r in histories} & {normalize(r['label'],True) for r in validation}:
        raise ValueError('Training/validation reference text is duplicated')


def input_file_hashes():
    paths = [OLD/(c+'.csv') for c in CONDITIONS if c != 'no_gan']
    paths += [OLD/'protocol.json',ROOT/'data/historical/review.json',
              ROOT/'data/evaluation/recognition_rois/manifest.csv',
              ROOT/'outputs/ocr_b3c_common_comparison/predictions.csv']
    paths += sorted(p for p in INITIAL.iterdir() if p.is_file())
    v1 = ROOT/'data/manifests/ocr/cer20_v1'
    paths += [v1/'protocol.json',*sorted(v1.glob('*.csv'))]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def evaluation_rows():
    old_predictions = [r for r in read_csv(ROOT/'outputs/ocr_b3c_common_comparison/predictions.csv')
                       if r['model'] == 'ocr_b3c_clean']
    expected = {r['region_id']:r for r in old_predictions}
    if len(expected) != 39:
        raise ValueError('Expected exactly the original 39 evaluation regions')
    rows = [r for r in read_csv(ROOT/'data/evaluation/recognition_rois/manifest.csv') if r['region_id'] in expected]
    if len(rows) != 39 or any(r['text'] != expected[r['region_id']]['reference'] for r in rows):
        raise ValueError('Frozen development references changed')
    if sum(len(normalize(r['text'],True)) for r in rows) != 662:
        raise ValueError('Evaluation denominator changed')
    return rows


def audit(check_images=True):
    protocol = json.loads((DIRECTORY/'protocol.json').read_text(encoding='utf-8'))
    if protocol['settings'] != SETTINGS or protocol['models'] != MODELS:
        raise ValueError('Approved settings changed')
    for section in ('source_files','code_files','manifest_files'):
        for relative,digest in protocol[section].items():
            if sha(ROOT/relative) != digest:
                raise ValueError('Frozen file changed: '+relative)
    val = read_csv(DIRECTORY/'validation.csv')
    if len(val) != 21 or Counter(page_id(r) for r in val) != {'page04':13,'page31':8}:
        raise ValueError('Validation split changed')
    evaluation = read_csv(DIRECTORY/'evaluation.csv')
    eval_fingerprints = [{'image_path':r['image_path'],'file_sha256':r['sha256']} for r in evaluation]
    seen_images = {}
    common = None
    for condition in CONDITIONS:
        rows = read_csv(DIRECTORY/(condition+'.csv'))
        original = [r for r in rows if r['source'] == 'input']
        history = [r for r in rows if r['source'] == 'historical']
        if (len(rows),len(original),len(history)) != (2529 if condition=='no_gan' else 4051,2448,81):
            raise ValueError('Unexpected data count: '+condition)
        if len({r['image_path'] for r in rows}) != len(rows):
            raise ValueError('Duplicate training image')
        signature = (original,history)
        if common is not None and signature != common:
            raise ValueError('Original/historical rows differ across conditions')
        common = signature
        assert_disjoint(rows,val,eval_fingerprints)
        sampler = SourceQuotaBatchSampler(rows,1,16,1000,.25,4060)
        if sampler.audit() != protocol['sampling'][condition]:
            raise ValueError('Sampling schedule changed: '+condition)
        seen_images.update({r['image_path']:r['file_sha256'] for r in rows})
    seen_images.update({r['image_path']:r['file_sha256'] for r in val})
    seen_images.update({r['image_path']:r['sha256'] for r in evaluation})
    if check_images:
        for relative,digest in seen_images.items():
            if sha(ROOT/relative) != digest:
                raise ValueError('Image changed: '+relative)
    return protocol


def prepare():
    if DIRECTORY.exists() and any(DIRECTORY.iterdir()):
        raise FileExistsError('Manifests already frozen; use --check')
    previous = json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
    sources = {}
    for condition in ('control','b2','b3c'):
        path = OLD/(condition+'.csv')
        if sha(path) != previous['datasets'][condition]['manifest_sha256']:
            raise ValueError('Source manifest changed: '+condition)
        sources[condition] = read_csv(path)
    originals = [r for r in sources['control'] if r['source']=='input']
    history = [r for r in sources['control'] if r['source']=='historical']
    if (len(originals),len(history)) != (2448,102):
        raise ValueError('Expected 2448 original images and 102 approved lines')
    train,val = split_historical(history)
    if (len(train),len(val)) != (81,21):
        raise ValueError('Expected 81 training and 21 validation lines')
    datasets = {'no_gan':originals+train}
    generated_counts = []
    for condition,rows in sources.items():
        if [r for r in rows if r['source']=='input'] != originals or [r for r in rows if r['source']=='historical'] != history:
            raise ValueError('Source originals/history differ')
        generated = [r for r in rows if r['source'] not in {'input','historical'}]
        if len(generated) != 1522:
            raise ValueError('Expected 1522 common generated images')
        generated_counts.append(Counter(r['label'] for r in generated))
        datasets[condition] = originals+generated+train
    if any(counts != generated_counts[0] for counts in generated_counts):
        raise ValueError('Generated counts per character differ')
    evaluation = evaluation_rows()
    eval_fingerprints = [{'image_path':r['image_path'],'file_sha256':r['sha256']} for r in evaluation]
    for rows in datasets.values():assert_disjoint(rows,val,eval_fingerprints)
    for name in MODELS.values():
        path = ROOT/'models'/name
        if path.exists() and any(path.iterdir()):
            raise FileExistsError('New model directory already in use: '+name)
    DIRECTORY.mkdir(parents=True)
    for condition,rows in datasets.items():write_csv(DIRECTORY/(condition+'.csv'),rows,FIELDS)
    write_csv(DIRECTORY/'validation.csv',val,FIELDS)
    write_csv(DIRECTORY/'evaluation.csv',evaluation)
    for path in DIRECTORY.glob('*.csv'):
        previous_manifest = ROOT/'data/manifests/ocr/cer20_v1'/path.name
        if sha(path) != sha(previous_manifest):
            raise ValueError('V2 must use exactly the V1 data split and image lists: '+path.name)
    manifests = {p.relative_to(ROOT).as_posix():sha(p) for p in DIRECTORY.glob('*.csv')}
    sampling = {c:SourceQuotaBatchSampler(r,1,16,1000,.25,4060).audit() for c,r in datasets.items()}
    if len({s['historical_schedule_sha256'] for s in sampling.values()}) != 1:
        raise ValueError('Historical presentations differ across conditions')
    if len({sampling[c]['glyph_label_schedule_sha256'] for c in ('control','b2','b3c')}) != 1:
        raise ValueError('GAN arm glyph label schedules differ')
    report = {
        'approved_date':'2026-11-30','settings':SETTINGS,'models':MODELS,
        'variant':'CER20_v2_partial_encoder',
        'comparison_factor':'Last two vision blocks and final LayerNorm learn at 1e-6; decoder remains 2e-5.',
        'initial_model':INITIAL.relative_to(ROOT).as_posix(),
        'validation_pages':VALIDATION_PAGES,'training_lines':81,'validation_lines':21,
        'evaluation_regions':39,'evaluation_no_space_N':662,'sampling':sampling,
        'selection':'Min validation no-space edit count at steps 0,50,...,1000; ties keep earlier step.',
        'augmentation':'Private fixed RNG stream; rotate with expanded white canvas; no crop; contrast; all training images.',
        'scope':'Development experiment only. No new independent author/page test. Old models trained on these validation lines.',
        'source_files':input_file_hashes(),
        'code_files':{p:sha(ROOT/p) for p in CODE_FILES},'manifest_files':manifests,
    }
    write_json(DIRECTORY/'protocol.json',report)
    audit()
    print('Frozen CER20: training 81 / validation 21 / evaluation 39; four conditions.',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.check:
        audit();print('CER20 frozen inputs verified. No training executed.')
    else:prepare()


if __name__ == '__main__':main()
