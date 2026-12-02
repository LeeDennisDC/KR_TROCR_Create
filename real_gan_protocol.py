"""Freeze the approved five-arm OCR comparison, keeping CER20 V2 optimization."""

import argparse
import ast
import json
from collections import Counter

from src.ocr.cer20_v2_protocol import (
    ROOT, INITIAL, SETTINGS, VALIDATION_PAGES, FIELDS, page_id, assert_disjoint, normalize,
    evaluation_rows, read_csv, write_csv, write_json, sha, audit as audit_old_v2,
)
from src.ocr.source_sampling import SourceQuotaBatchSampler
from src.gan.select_real_teacher_data import verify_context as verify_selection, validate_cache, REVIEW

DIRECTORY = ROOT/'data/manifests/ocr/real_gan'
SELECTED = ROOT/'data/manifests/ocr/real_teacher_common'
CONDITIONS = ('no_gan','control','b2','q2','q3')
MODELS = {c:'ocr_real_gan_'+c for c in CONDITIONS}
CODE_FILES = [*['src/ocr/real_gan_'+name+'.py' for name in
                ('protocol','runtime','train','run','evaluate','data')],
              'src/ocr/cer20_v2_protocol.py','src/ocr/cer20_v2_runtime.py','src/ocr/cer20_v2_train.py',
              'src/ocr/content_train.py','src/ocr/source_sampling.py','src/ocr/evaluate.py',
              'src/ocr/historical_data.py','src/gan/select_real_teacher_data.py','OCR_REAL_GAN_train.cmd']


def verify_unchanged_algorithms():
    for suffix,names in [('train',('train','validate_completion','save_model')),
                         ('runtime',('WeakAugmentation','AugmentedTrainingDataset','configure_model',
                                     'recognize','should_select','optimizer_groups','set_partial_training_mode',
                                     'frozen_encoder_digest'))]:
        old = ast.parse((ROOT/'src/ocr'/('cer20_v2_'+suffix+'.py')).read_text(encoding='utf-8'))
        new = ast.parse((ROOT/'src/ocr'/('real_gan_'+suffix+'.py')).read_text(encoding='utf-8'))
        for name in names:
            a = next(n for n in old.body if getattr(n,'name',None)==name)
            b = next(n for n in new.body if getattr(n,'name',None)==name)
            if ast.dump(a) != ast.dump(b):
                raise ValueError('OCR calculation differs from approved V2: '+name)
    trees = [ast.parse((ROOT/p).read_text(encoding='utf-8')) for p in
             ('src/ocr/content_train.py','src/ocr/real_gan_data.py')]
    for name in ('encode_label','GlyphDataset'):
        nodes = [next(n for n in tree.body if getattr(n,'name',None)==name) for tree in trees]
        if name=='GlyphDataset':
            for node in nodes:
                for item in ast.walk(node):
                    if isinstance(item,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='allowed' for t in item.targets):
                        item.value = ast.Constant(value='GENERATED_PATH_ALLOWLIST_ONLY')
        if ast.dump(nodes[0])!=ast.dump(nodes[1]):
            raise ValueError('OCR data/label algorithm changed: '+name)


def sources():
    paths = [SELECTED/'protocol.json',*[SELECTED/(c+'_generated.csv') for c in CONDITIONS[1:]],
             SELECTED/'matched_counts.csv',REVIEW/'quality_protocol.json',REVIEW/'review.csv',REVIEW/'ocr_triage.csv',
             ROOT/'data/manifests/gan_teacher_historical/clean_gan_input.csv',
             ROOT/'data/manifests/gan_teacher_historical/real_train.csv',
             ROOT/'data/manifests/gan_teacher_historical/real_validation.csv',
             ROOT/'data/manifests/ocr/cer20_v2/protocol.json',
             ROOT/'data/manifests/ocr/cer20_v2/no_gan.csv',ROOT/'data/manifests/ocr/cer20_v2/validation.csv',
             ROOT/'data/historical/review.json',ROOT/'data/evaluation/recognition_rois/manifest.csv']
    paths += [p for p in INITIAL.iterdir() if p.is_file()]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def prepare():
    if DIRECTORY.exists():
        raise FileExistsError('Preserve existing OCR protocol')
    audit_old_v2()
    verify_selection()
    verify_unchanged_algorithms()
    selected_protocol = json.loads((SELECTED/'protocol.json').read_text(encoding='utf-8'))
    if (sha(REVIEW/'review.csv')!=selected_protocol['review_sha256']
            or sha(REVIEW/'ocr_triage.csv')!=selected_protocol['cache_sha256']):
        raise ValueError('Finalized selection review/cache changed')
    for name,digest in selected_protocol['csv_sha256'].items():
        if sha(SELECTED/name) != digest:
            raise ValueError('Selected generated list changed')
    review = read_csv(REVIEW/'review.csv')
    cache = validate_cache(review,read_csv(REVIEW/'ocr_triage.csv'))
    by_path = {r['image_path']:r for r in review}
    inputs = read_csv(ROOT/'data/manifests/gan_teacher_historical/clean_gan_input.csv')
    originals = [dict(image_path=r['image_path'],label=r['character'],source='input',
                      selection_source='reviewed_real_crop' if 'historical_' in r['image_path'] else 'source_clean',
                      file_sha256=sha(ROOT/r['image_path'])) for r in inputs]
    previous = ROOT/'data/manifests/ocr/cer20_v2'
    historical = [r for r in read_csv(previous/'no_gan.csv') if r['source']=='historical']
    validation = read_csv(previous/'validation.csv')
    real_sources = []
    for name in ('real_train.csv','real_validation.csv'):
        real_sources += read_csv(ROOT/'data/manifests/gan_teacher_historical'/name)
    training_line_paths = {r['image_path'] for r in historical}
    if len(real_sources)!=279 or any(r['source_line_path'] not in training_line_paths for r in real_sources):
        raise ValueError('Real glyphs must come only from the 81 training lines')
    evaluation = evaluation_rows()
    datasets = {'no_gan':originals+historical}
    common_counts = None
    for condition in CONDITIONS[1:]:
        generated = read_csv(SELECTED/(condition+'_generated.csv'))
        if len(generated) != 1304:
            raise ValueError('Expected frozen 1304 generated samples')
        counts = Counter(r['label'] for r in generated)
        if len(counts)!=157 or (common_counts is not None and counts!=common_counts):
            raise ValueError('Generated per-class counts differ')
        common_counts = counts
        for row in generated:
            decision = by_path[row['image_path']]
            if (decision['decision']!='사용' or decision['character']!=row['label']
                    or cache[row['image_path']]['auto_decision']!='자동통과후보'
                    or row['source']!='gan_real_teacher_'+condition):
                raise ValueError('Generated sample is not an approved automatic candidate')
        datasets[condition] = originals+generated+historical
    if len(originals)!=2727 or len(historical)!=81:
        raise ValueError('Expected 2727 original glyphs and 81 historical lines')
    for name in MODELS.values():
        path = ROOT/'models'/name
        if path.exists() and any(path.iterdir()):
            raise FileExistsError('New model path already in use: '+name)
    if (ROOT/'outputs/ocr_real_gan').exists():
        raise FileExistsError('Preserve existing evaluation output')
    DIRECTORY.mkdir(parents=True)
    for condition,rows in datasets.items():
        write_csv(DIRECTORY/(condition+'.csv'),rows,FIELDS)
    write_csv(DIRECTORY/'validation.csv',validation,FIELDS)
    write_csv(DIRECTORY/'evaluation.csv',evaluation)
    sampling = {c:SourceQuotaBatchSampler(rows,1,16,1000,.25,4060).audit() for c,rows in datasets.items()}
    if len({s['historical_schedule_sha256'] for s in sampling.values()}) != 1:
        raise ValueError('Historical sampling differs')
    if len({sampling[c]['glyph_label_schedule_sha256'] for c in CONDITIONS[1:]}) != 1:
        raise ValueError('GAN-arm label sampling differs')
    write_json(DIRECTORY/'protocol.json',dict(approved_date='2026-12-02',settings=SETTINGS,models=MODELS,
        initial_model=INITIAL.relative_to(ROOT).as_posix(),variant='real_gan_five_arm_partial_encoder',
        comparison_factor='Same OCR V2; no GAN/control/B2/Q2/Q3 generated input. All arms share 2727 originals.',
        original_images=2727,generated_images_per_GAN_arm=1304,generated_classes=157,
        training_lines=81,validation_lines=21,validation_pages=VALIDATION_PAGES,evaluation_regions=39,
        evaluation_no_space_N=662,sampling=sampling,
        source_files=sources(),code_files={p:sha(ROOT/p) for p in CODE_FILES},
        manifest_files={p.relative_to(ROOT).as_posix():sha(p) for p in DIRECTORY.glob('*.csv')},
        selection='Min validation no-space errors at attempts 0,50,...,1000; earliest tie.',
        scope='Repeated development only; no new independent test. Real glyphs come from the same 81 training lines. '
              'Same recognizer screening introduces selection bias; no guarantee of CER20.'))
    audit()
    print('Frozen five OCR conditions: no GAN 2808; four GAN arms 4112 each; validation 21; development 39.')


def audit(check_images=True):
    protocol = json.loads((DIRECTORY/'protocol.json').read_text(encoding='utf-8'))
    if protocol['settings']!=SETTINGS or protocol['models']!=MODELS:
        raise ValueError('Approved OCR settings changed')
    verify_unchanged_algorithms()
    for section in ('source_files','code_files','manifest_files'):
        for relative,digest in protocol[section].items():
            if sha(ROOT/relative)!=digest:
                raise ValueError('Frozen dependency changed: '+relative)
    validation = read_csv(DIRECTORY/'validation.csv')
    evaluation = read_csv(DIRECTORY/'evaluation.csv')
    if len(evaluation)!=39 or sum(len(normalize(r['text'],True)) for r in evaluation)!=662:
        raise ValueError('Development evaluation scope changed')
    if len(validation)!=21 or Counter(page_id(r) for r in validation)!={'page04':13,'page31':8}:
        raise ValueError('Validation scope changed')
    fingerprints = [dict(image_path=r['image_path'],file_sha256=r['sha256']) for r in evaluation]
    images = {r['image_path']:r['file_sha256'] for r in validation}
    images.update({r['image_path']:r['sha256'] for r in evaluation})
    common = None
    generated_counts = None
    for condition in CONDITIONS:
        rows = read_csv(DIRECTORY/(condition+'.csv'))
        originals = [r for r in rows if r['source']=='input']
        historical = [r for r in rows if r['source']=='historical']
        if (len(rows),len(originals),len(historical)) != (2808 if condition=='no_gan' else 4112,2727,81):
            raise ValueError('Training data count changed')
        if len({r['image_path'] for r in rows})!=len(rows):
            raise ValueError('Duplicate OCR training paths')
        if common is not None and (originals,historical)!=common:
            raise ValueError('Original/historical rows differ')
        common = (originals,historical)
        if condition!='no_gan':
            counts = Counter(r['label'] for r in rows if r['source'] not in ('input','historical'))
            if generated_counts is not None and counts!=generated_counts:
                raise ValueError('Generated class counts differ')
            generated_counts = counts
        assert_disjoint(rows,validation,fingerprints)
        if SourceQuotaBatchSampler(rows,1,16,1000,.25,4060).audit()!=protocol['sampling'][condition]:
            raise ValueError('Sampling changed')
        images.update({r['image_path']:r['file_sha256'] for r in rows})
    if check_images:
        for relative,digest in images.items():
            if sha(ROOT/relative)!=digest:
                raise ValueError('OCR image changed: '+relative)
    return protocol


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if args.check:
        audit();print('Five-arm OCR inputs verified. No training executed.')
    else:
        prepare()
