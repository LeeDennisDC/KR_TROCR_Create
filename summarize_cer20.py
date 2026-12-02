"""Recount CER20 saved predictions without training or new OCR inference."""

import json
import math

from src.ocr.cer20_protocol import ROOT,DIRECTORY,CONDITIONS,MODELS,audit,read_csv,write_csv,write_json,sha
from src.ocr.cer20_evaluate import OUTPUT,completed_report_matches
from src.ocr.evaluate import normalize,edit_counts

ANALYSIS = ROOT/'outputs/ocr_cer20_analysis'


def score(records,prefix):
    totals = dict.fromkeys(['S','D','I','N'],0)
    for row in records:
        reference = normalize(row['reference'],prefix=='no_space')
        prediction = normalize(row['prediction'],prefix=='no_space')
        s,d,i = edit_counts(reference,prediction)
        values = {'S':s,'D':d,'I':i,'N':len(reference)}
        for key,value in values.items():
            if value != int(row[prefix+'_'+key]):
                raise ValueError('Saved edit counts disagree: '+row['region_id'])
            totals[key] += value
        if not math.isclose((s+d+i)/len(reference),float(row[prefix+'_CER']),abs_tol=1e-12):
            raise ValueError('Saved region CER disagrees')
    totals['errors'] = sum(totals[k] for k in ['S','D','I'])
    totals['CER'] = totals['errors']/totals['N']
    return totals


def main():
    if ANALYSIS.exists() and any(ANALYSIS.iterdir()):
        raise FileExistsError('Existing analysis is preserved; inspect before changing it')
    audit();completed_report_matches()
    hwp = ROOT/'docs/2025254003 이동채 _ 메인논문.hwp'
    hwp_before = sha(hwp)
    saved = read_csv(OUTPUT/'predictions.csv')
    previous_summary = {r['model']:r for r in read_csv(OUTPUT/'summary.csv')}
    if len(saved)!=156:raise ValueError('Expected 156 stored predictions')
    evaluation = {r['region_id']:r for r in read_csv(DIRECTORY/'evaluation.csv')}
    validation = {r['image_path']:r for r in read_csv(DIRECTORY/'validation.csv')}
    grouped = {};results = [];strata = []
    for condition in CONDITIONS:
        name = MODELS[condition]
        rows = [r for r in saved if r['model']==name]
        if len(rows)!=39 or {r['region_id'] for r in rows} != set(evaluation):
            raise ValueError('Development evaluation membership changed')
        grouped[condition] = {r['region_id']:r for r in rows}
        for row in rows:
            if row['reference'] != evaluation[row['region_id']]['text']:
                raise ValueError('Development reference changed')
            if (OUTPUT/name/(row['region_id']+'.txt')).read_text(encoding='utf-8') != row['prediction']:
                raise ValueError('Stored TXT disagrees with prediction CSV')
        completion = json.loads((ROOT/'models'/name/'completion.json').read_text(encoding='utf-8'))
        history = read_csv(ROOT/'models'/name/'validation_history.csv')
        selected = min(history,key=lambda r:(int(r['no_space_errors']),int(r['update_attempt'])))
        selected_predictions = read_csv(ROOT/'models'/name/'best_validation_predictions.csv')
        if len(selected_predictions)!=21 or {r['image_path'] for r in selected_predictions}!=set(validation):
            raise ValueError('Selected validation membership changed')
        if any(r['reference']!=validation[r['image_path']]['label'] for r in selected_predictions):
            raise ValueError('Validation references changed')
        selected_score = score(selected_predictions,'no_space')
        if not math.isclose(selected_score['CER'],float(selected['no_space_CER']),abs_tol=1e-12):
            raise ValueError('Selected validation aggregation disagrees')
        strict = score(rows,'strict');no_space = score(rows,'no_space')
        for prefix,metrics in [('strict',strict),('no_space',no_space)]:
            if metrics['N'] != (837 if prefix=='strict' else 662):raise ValueError('Scope changed')
            for key,value in metrics.items():
                if not math.isclose(value,float(previous_summary[name][prefix+'_'+key]),abs_tol=1e-12):
                    raise ValueError('Summary aggregation disagrees')
        result = {'condition':condition,'selected_attempt':int(selected['update_attempt']),
                  'selected_actual_updates':completion['selected_actual_optimizer_steps'],
                  'completed_actual_updates':completion['actual_optimizer_steps'],
                  'baseline_validation_no_space_CER':float(history[0]['no_space_CER']),
                  'selected_validation_no_space_CER':selected_score['CER'],
                  'final_validation_no_space_CER':float(history[-1]['no_space_CER']),
                  'development_strict_CER':strict['CER'],
                  'development_no_space_CER':no_space['CER'],
                  'development_no_space_errors':no_space['errors'],
                  'target_met':no_space['CER']<=.20}
        results.append(result)
        for contains_cjk in [False,True]:
            subset = [r for r in rows if any('\u3400'<=c<='\u9fff' for c in r['reference']) == contains_cjk]
            metrics = score(subset,'no_space')
            strata.append({'condition':condition,'reference_contains_cjk':contains_cjk,
                           'regions':len(subset),**metrics})
    for row in results:
        row['development_delta_vs_no_gan_pp'] = 100*(row['development_no_space_CER']-results[0]['development_no_space_CER'])
        row['development_delta_vs_control_pp'] = 100*(row['development_no_space_CER']-results[1]['development_no_space_CER'])
    pairs = []
    for baseline,candidate in [('no_gan','control'),('no_gan','b2'),('no_gan','b3c'),('control','b2'),('control','b3c')]:
        for prefix in ['strict','no_space']:
            fewer=more=tied=delta=0
            for region,row in grouped[candidate].items():
                other = grouped[baseline][region]
                difference = sum(int(row[prefix+'_'+k])-int(other[prefix+'_'+k]) for k in ['S','D','I'])
                fewer += difference<0;more += difference>0;tied += difference==0;delta += difference
            pairs.append({'baseline':baseline,'candidate':candidate,'metric':prefix,
                          'candidate_fewer_error_regions':fewer,'candidate_more_error_regions':more,
                          'tied_regions':tied,'candidate_minus_baseline_errors':delta,
                          'CER_difference_percentage_points':100*delta/(662 if prefix=='no_space' else 837)})
    ANALYSIS.mkdir(parents=True)
    write_csv(ANALYSIS/'summary.csv',results)
    write_csv(ANALYSIS/'paired_comparison.csv',pairs)
    write_csv(ANALYSIS/'reference_strata.csv',strata)
    lines = ['CER20 v1 사용자 실행 결과 검증 — 2026-11-30','',
             '네 조건 1,000회 학습 시도와 검증 21회씩, 저장된 개발 예측 156개를 확인했다.',
             '새 학습·추론 없이 원래 예측/TXT·편집 오류·집계·선택 기준·해시를 검증했다.','',
             '조건 / 선택 시도 / 선택 실제 갱신 / 완료 실제 갱신 / 검증 CER / 개발 CER(공백 제외)']
    for row in results:
        lines.append(f'{row["condition"]} / {row["selected_attempt"]} / {row["selected_actual_updates"]} / '
                     f'{row["completed_actual_updates"]} / {row["selected_validation_no_space_CER"]:.4%} / '
                     f'{row["development_no_space_CER"]:.4%}')
    lines += ['','목표와 직접 비교',
              '개발 공백 제외 CER 20% 이하인 조건은 0개다.',
              'GAN 없음의 오류 480개가 가장 적었다. 대조 GAN 502개, B2 481개, B3-C 486개다.',
              'B2와 B3-C는 이번 대조 GAN보다 각각 21개·16개 적지만, GAN 없음보다는 1개·6개 많았다.',
              'B3-C는 GAN 없음과 공백 포함 오류 수가 같고 공백 제외는 6개 많았다.',
              '이번 네 조건의 관찰만으로 GAN 사용 자체가 더 낫다고 결론 내리지 않는다.','',
              '검증 추이',
              '시작 상태의 검증 공백 제외 CER은 모두 76.3240%였다.',
              '검증 최저 CER은 56.3863~58.2555%였고 마지막 1,000회에서는 모두 최저 상태보다 높았다.',
              '낮은 훈련 손실만으로 일반화 향상을 판정하거나 더 오래 학습하면 해결된다고 단정하지 않는다.',
              '검증 21줄에서도 20%와 큰 차이가 남아 기본 인식 적응·자료 표현의 후속 진단이 필요하다.','',
              '범위와 보존',
              '평가에는 기존 개발 39개 영역 전체를 유지했다. 한자·문장부호·어려운 줄을 새로 제외하지 않았다.',
              '한자 포함 여부 분해는 설명용이며 reference_strata.csv에 전체와 함께 기록했다.',
              '기존 102줄·최종 상태 선택 실험과 이번 81줄·검증 선택 실험을 단일 요인의 비교로 해석하지 않는다.',
              '약한 변형·검증 분리·선택 정책의 변화가 함께 있으므로 변형 하나만의 효과로 해석하지 않는다.',
              '새 독립 문헌/작성자 시험이 아니고 단일 seed 개발 비교다.',
              'docs/2025254003 이동채 _ 메인논문.hwp는 수정하지 않았다.','',
              '다음 설계 후보(사용자 확인 전)',
              '기존 이미지 인코더 전체 고정을 풀고 마지막 두 Transformer 블록과 마지막 LayerNorm만',
              '낮은 학습률로 적응시키는 비교를 제안한다. 디코더와 자료·검증·GAN 네 조건은 유지한다.',
              '보존한 가중치 구조에서 이 부분의 파라미터는 14,172,672개다.',
              '이는 후속 가설이며 20% 달성을 보장하지 않는다. 사용자 확인 없이 구현·학습하지 않는다.']
    (ANALYSIS/'분석결과.txt').write_text('\n'.join(lines),encoding='utf-8')
    if sha(hwp)!=hwp_before:raise ValueError('Thesis HWP changed during analysis')
    write_json(ANALYSIS/'verification.json',{
        'protocol_sha256':sha(DIRECTORY/'protocol.json'),
        'source_evaluation_verification_sha256':sha(OUTPUT/'verification.json'),
        'analysis_code_sha256':sha(__import__('pathlib').Path(__file__)),
        'predictions_recounted':156,'validation_predictions_recounted':84,
        'training_rerun':False,'inference_rerun':False,'thesis_hwp_unchanged_sha256':hwp_before,
        'files':{p.name:sha(p) for p in ANALYSIS.iterdir() if p.is_file()},
    })
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
