"""Recount saved five-arm OCR results without training or new inference."""

import json
import math
from collections import Counter

from src.ocr.real_gan_protocol import ROOT,DIRECTORY,CONDITIONS,MODELS,audit,read_csv,write_csv,write_json,sha
from src.ocr.real_gan_evaluate import OUTPUT,completed_report_matches
from src.ocr.summarize_cer20 import score
from src.ocr.evaluate import normalize

ANALYSIS = ROOT/'outputs/ocr_real_gan_analysis'


def main():
    if ANALYSIS.exists():
        raise FileExistsError('Preserve existing five-arm analysis')
    audit()
    completed_report_matches()
    hwp = next((ROOT/'docs').glob('2025254003*.hwp'))
    before = sha(hwp)
    predictions = read_csv(OUTPUT/'predictions.csv')
    if len(predictions)!=195:
        raise ValueError('Expected 195 development predictions')
    references = {r['region_id']:r for r in read_csv(DIRECTORY/'evaluation.csv')}
    validation = {r['image_path']:r for r in read_csv(DIRECTORY/'validation.csv')}
    summaries = {r['model']:r for r in read_csv(OUTPUT/'summary.csv')}
    results, grouped = [], {}
    for condition in CONDITIONS:
        name = MODELS[condition]
        folder = ROOT/'models'/name
        records = [r for r in predictions if r['model']==name]
        if len(records)!=39 or {r['region_id'] for r in records}!=set(references):
            raise ValueError('Development membership changed')
        grouped[condition] = {r['region_id']:r for r in records}
        for row in records:
            if row['reference']!=references[row['region_id']]['text']:
                raise ValueError('Reference changed')
            if (OUTPUT/name/(row['region_id']+'.txt')).read_text(encoding='utf-8')!=row['prediction']:
                raise ValueError('TXT prediction changed')
        scores = {prefix:score(records,prefix) for prefix in ('strict','no_space')}
        for prefix,metric in scores.items():
            for key,value in metric.items():
                if not math.isclose(value,float(summaries[name][prefix+'_'+key]),abs_tol=1e-12):
                    raise ValueError('Summary mismatch')
        saved_validation = read_csv(folder/'best_validation_predictions.csv')
        if len(saved_validation)!=21 or {r['image_path'] for r in saved_validation}!=set(validation):
            raise ValueError('Validation membership changed')
        if any(r['reference']!=validation[r['image_path']]['label'] for r in saved_validation):
            raise ValueError('Validation reference changed')
        val_score = score(saved_validation,'no_space')
        completion = json.loads((folder/'completion.json').read_text(encoding='utf-8'))
        if val_score['errors']!=completion['selected_validation_errors']:
            raise ValueError('Selected validation mismatch')
        history = read_csv(folder/'validation_history.csv')
        results.append(dict(condition=condition,selected_attempt=completion['selected_update_attempt'],
            selected_actual_updates=completion['selected_actual_optimizer_steps'],
            final_actual_updates=completion['actual_optimizer_steps'],
            validation_no_space_CER=val_score['CER'],
            last_validation_no_space_CER=float(history[-1]['no_space_CER']),
            development_strict_CER=scores['strict']['CER'],
            development_no_space_CER=scores['no_space']['CER'],
            development_no_space_errors=scores['no_space']['errors'],
            strict_S=scores['strict']['S'],strict_D=scores['strict']['D'],strict_I=scores['strict']['I'],
            no_space_S=scores['no_space']['S'],no_space_D=scores['no_space']['D'],no_space_I=scores['no_space']['I'],
            exact_matches=sum(normalize(r['reference'])==normalize(r['prediction']) for r in records),
            target_met=scores['no_space']['CER']<=.20,
            encoder_gradients_observed=completion['encoder_gradients_observed'],
            frozen_encoder_preserved=completion['frozen_encoder_initial_sha256']==completion['frozen_encoder_final_sha256']))
    index = {r['condition']:r for r in results}
    for row in results:
        for baseline in ('no_gan','control','q2'):
            row['difference_vs_'+baseline+'_errors'] = row['development_no_space_errors']-index[baseline]['development_no_space_errors']
    pairs = []
    for baseline in ('no_gan','control','q2'):
        for region, new in grouped['q3'].items():
            old = grouped[baseline][region]
            errors = lambda row:sum(int(row['no_space_'+k]) for k in ('S','D','I'))
            delta = errors(new)-errors(old)
            pairs.append(dict(baseline=baseline,region_id=region,baseline_errors=errors(old),q3_errors=errors(new),
                              q3_minus_baseline_errors=delta,change='better' if delta<0 else 'worse' if delta>0 else 'tie'))
    labels = set(json.loads((ROOT/'data/manifests/gan_real_teacher/protocol.json').read_text(encoding='utf-8'))['label_to_index'])
    training_chars = set(''.join(normalize(r['label'],True) for r in read_csv(DIRECTORY/'no_gan.csv') if r['source']=='historical'))
    counts = Counter(''.join(normalize(r['text'],True) for r in references.values()))
    inventory = [dict(character=c,reference_occurrences=n,in_GAN_label_set=c in labels,
                      in_81_training_line_texts=c in training_chars) for c,n in sorted(counts.items())]
    coverage = dict(reference_N=sum(counts.values()),reference_unique_characters=len(counts),GAN_labels=len(labels),
                    reference_occurrences_in_GAN_labels=sum(n for c,n in counts.items() if c in labels),
                    reference_occurrences_in_training_lines=sum(n for c,n in counts.items() if c in training_chars),
                    scope='Text coverage only; not character error attribution or a causal diagnosis.')
    ANALYSIS.mkdir(parents=True)
    write_csv(ANALYSIS/'summary.csv',results)
    write_csv(ANALYSIS/'q3_paired_changes.csv',pairs)
    write_csv(ANALYSIS/'reference_character_coverage.csv',inventory)
    write_json(ANALYSIS/'character_coverage.json',coverage)
    lines = ['실제 필체 GAN 다섯 OCR 비교 검증 — 2026-12-02','',
             '새 학습·추론 없이 개발 예측 195개와 선택 검증 예측 105개를 재집계했다.',
             '고정 자료·모델 해시·선택 규칙·실제 갱신·인코더 고정 부분 보존·TXT 일치를 확인했다.','']
    for row in results:
        lines.append(f'{row["condition"]}: 개발 공백 제외 {row["development_no_space_CER"]:.4%}, '
                     f'공백 포함 {row["development_strict_CER"]:.4%}, 오류 {row["development_no_space_errors"]}, '
                     f'검증 {row["validation_no_space_CER"]:.4%}, 선택 {row["selected_attempt"]}회 '
                     f'(실제 {row["selected_actual_updates"]}회), 최종 실제 {row["final_actual_updates"]}회.')
    lines += ['','20% 목표를 달성한 조건은 없다. 이번 비교에서 GAN 없음이 491개 오류로 가장 적었다.',
              'Q3는 Q2와 control보다 공백 제외 오류가 각각 2개 많고 GAN 없음보다 4개 많았다.',
              'B2보다는 15개 적지만 이 비교만으로 제안 방식의 전반적 개선을 주장하지 않는다.',
              '실제 필체 교사의 내부 분류 개선과 자기 교사 CE 감소가 문헌 OCR 개선으로 이어지지는 않았다.',
              '자동 선별 후보 수·소형 분류기 정확도를 OCR 성과로 대신하지 않는다.',
              '기존 모델보다 나은 영역만 골라 전체 성능으로 제시하거나 어려운 문자·영역을 빼지 않는다.',
              '단일 seed·반복 개발 자료이며 독립 작성자·새 문헌 시험이 아니다.',
              '대부분의 오류가 남아 있어 이 결과만으로 학습 횟수 또는 새 가중치를 임의 확정하지 않는다.',
              '문자 범위·한 글자 증강과 줄 인식의 차이를 분리해 후속 설계를 검토한다.',
              '문자 범위 집계는 분류 오류 귀속이나 원인 입증이 아니다. character_coverage.json을 참고한다.',
              '논문 HWP와 완료 모델·예측은 보존했다.']
    (ANALYSIS/'분석결과.txt').write_text('\n'.join(lines),encoding='utf-8')
    if sha(hwp)!=before:
        raise ValueError('HWP changed')
    write_json(ANALYSIS/'verification.json',dict(development_predictions_recounted=195,validation_predictions_recounted=105,
               new_inference=0,new_training=0,thesis_hwp_sha256=before,
               protocol_sha256=sha(DIRECTORY/'protocol.json'),evaluation_verification_sha256=sha(OUTPUT/'verification.json'),
               files={p.name:sha(p) for p in ANALYSIS.iterdir() if p.is_file()}))
    print(json.dumps(dict(results=results,character_coverage=coverage),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
