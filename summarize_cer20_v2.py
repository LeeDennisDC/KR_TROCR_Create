"""Verify saved v2 predictions and compare against frozen v1, with no inference."""

import json
import math

from src.ocr.cer20_v2_protocol import ROOT,DIRECTORY,CONDITIONS,MODELS,audit,read_csv,write_csv,write_json,sha
from src.ocr.cer20_v2_evaluate import OUTPUT,completed_report_matches
from src.ocr.summarize_cer20 import score

ANALYSIS = ROOT/'outputs/ocr_cer20_v2_analysis'


def main():
    if ANALYSIS.exists() and any(ANALYSIS.iterdir()):
        raise FileExistsError('Existing v2 analysis is preserved')
    audit();completed_report_matches()
    hwp = next((ROOT/'docs').glob('2025254003*.hwp'))
    hwp_before = sha(hwp)
    predictions = read_csv(OUTPUT/'predictions.csv')
    if len(predictions)!=156:raise ValueError('Expected 156 development predictions')
    references = {r['region_id']:r for r in read_csv(DIRECTORY/'evaluation.csv')}
    validation = {r['image_path']:r for r in read_csv(DIRECTORY/'validation.csv')}
    saved = {r['model']:r for r in read_csv(OUTPUT/'summary.csv')}
    previous = {r['model']:r for r in read_csv(ROOT/'outputs/ocr_cer20_v1/summary.csv')}
    results = []
    for condition in CONDITIONS:
        name = MODELS[condition];folder = ROOT/'models'/name
        rows = [r for r in predictions if r['model']==name]
        if len(rows)!=39 or {r['region_id'] for r in rows}!=set(references):
            raise ValueError('Evaluation membership changed')
        for row in rows:
            if row['reference']!=references[row['region_id']]['text']:
                raise ValueError('Evaluation label changed')
            if (OUTPUT/name/(row['region_id']+'.txt')).read_text(encoding='utf-8')!=row['prediction']:
                raise ValueError('TXT differs from saved prediction')
        strict = score(rows,'strict');no_space = score(rows,'no_space')
        for prefix,metrics in [('strict',strict),('no_space',no_space)]:
            for key,value in metrics.items():
                if not math.isclose(value,float(saved[name][prefix+'_'+key]),abs_tol=1e-12):
                    raise ValueError('Summary mismatch')
        val_predictions = read_csv(folder/'best_validation_predictions.csv')
        if len(val_predictions)!=21 or {r['image_path'] for r in val_predictions}!=set(validation):
            raise ValueError('Validation membership changed')
        if any(r['reference']!=validation[r['image_path']]['label'] for r in val_predictions):
            raise ValueError('Validation label changed')
        val_score = score(val_predictions,'no_space')
        selection = json.loads((folder/'selection.json').read_text(encoding='utf-8'))
        if val_score['errors']!=selection['no_space_errors']:raise ValueError('Selection mismatch')
        completion = json.loads((folder/'completion.json').read_text(encoding='utf-8'))
        old = previous['ocr_cer20_'+condition]
        results.append({'condition':condition,'selected_attempt':completion['selected_update_attempt'],
            'selected_actual_updates':completion['selected_actual_optimizer_steps'],
            'final_actual_updates':completion['actual_optimizer_steps'],
            'validation_no_space_CER':val_score['CER'],'development_strict_CER':strict['CER'],
            'development_no_space_CER':no_space['CER'],'development_no_space_errors':no_space['errors'],
            'v1_development_no_space_CER':float(old['no_space_CER']),
            'v2_minus_v1_errors':no_space['errors']-int(old['no_space_errors']),
            'v2_minus_v1_percentage_points':100*(no_space['CER']-float(old['no_space_CER'])),
            'target_met':no_space['CER']<=.20,
            'encoder_gradients_observed':completion['encoder_gradients_observed'],
            'frozen_encoder_preserved':completion['frozen_encoder_initial_sha256']==completion['frozen_encoder_final_sha256']})
    for row in results:
        row['difference_vs_no_gan_errors'] = row['development_no_space_errors']-results[0]['development_no_space_errors']
        row['difference_vs_control_errors'] = row['development_no_space_errors']-results[1]['development_no_space_errors']
    ANALYSIS.mkdir(parents=True)
    write_csv(ANALYSIS/'summary.csv',results)
    lines = ['CER20 v2 완료 결과 검증 — 2026-11-30','',
             '새 학습·추론 없이 개발 예측 156개와 선택 검증 예측 84개를 재집계했다.',
             '상태 선택·모델 해시·고정 인코더 보존·학습 대상 기울기·원문 TXT 일치를 확인했다.','']
    for r in results:
        lines.append(f'{r["condition"]}: 검증 {r["validation_no_space_CER"]:.4%}, 개발 공백 포함 '
                     f'{r["development_strict_CER"]:.4%}, 공백 제외 {r["development_no_space_CER"]:.4%}, '
                     f'오류 {r["development_no_space_errors"]}개, 선택 시도 {r["selected_attempt"]}, '
                     f'선택 실제 갱신 {r["selected_actual_updates"]}, 완료 실제 갱신 {r["final_actual_updates"]}')
    lines += ['','목표 20% 이하에 도달한 조건은 없다.',
              'v2에서는 GAN 없음이 479개 오류로 가장 적었다. 대조 GAN 481개, B2 486개, B3-C 493개다.',
              '이번 v2에서 GAN 개량 방식이 대조 GAN보다 좋았다는 결과는 확인되지 않았다.',
              'v1 대비 오류 변화는 GAN 없음 -1개, 대조 GAN -21개, B2 +5개, B3-C +7개다.',
              '인코더 일부 적응의 효과가 조건별로 달라 이를 일관된 개선으로 표현하지 않는다.',
              '기존 39개 개발 영역과 공백 제외 분모 662를 유지했다. 어려운 영역을 추가 제외하지 않았다.',
              '단일 seed의 반복 개발 자료이며 새 작성자·독립 문헌 평가로 확대하지 않는다.',
              '검증에서도 CER 56~59%로 높다. 횟수·학습률만 반복 변경하기 전 남은 오류의 원인을 확인해야 한다.',
              '후속 설계는 단일 글자 학습과 문헌 줄 인식의 차이, 문자 범위, 학습 표본 비중을 분리해 검토한다.',
              '새 설정은 이번 결과만 보고 임의로 확정하거나 학습하지 않는다.',
              '논문 HWP·기존 원자료·모델·평가 예측은 수정하지 않았다.']
    (ANALYSIS/'분석결과.txt').write_text('\n'.join(lines),encoding='utf-8')
    if sha(hwp)!=hwp_before:raise ValueError('Thesis HWP changed')
    write_json(ANALYSIS/'verification.json',{'predictions_recounted':156,'validation_predictions_recounted':84,
        'inference_rerun':False,'training_rerun':False,'protocol_sha256':sha(DIRECTORY/'protocol.json'),
        'source_verification_sha256':sha(OUTPUT/'verification.json'),'thesis_hwp_unchanged_sha256':hwp_before,
        'files':{p.name:sha(p) for p in ANALYSIS.iterdir() if p.is_file()}})
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
