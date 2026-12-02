"""Evaluate the five validation-selected models once on the unchanged 39 ROIs."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import TrOCRProcessor,VisionEncoderDecoderModel

from src.ocr.real_gan_protocol import ROOT,DIRECTORY,CONDITIONS,MODELS,SETTINGS,audit,read_csv,write_csv,write_json,sha
from src.ocr.real_gan_runtime import configure_model,recognize
from src.ocr.real_gan_train import validate_completion
from src.ocr.evaluate import write_report

OUTPUT = ROOT/'outputs/ocr_real_gan'


def completed_report_matches():
    record = json.loads((OUTPUT/'verification.json').read_text(encoding='utf-8'))
    if record['protocol_sha256'] != sha(DIRECTORY/'protocol.json'):
        raise ValueError('Evaluation belongs to a different protocol')
    for condition in CONDITIONS:
        validate_completion(condition)
        path = ROOT/'models'/MODELS[condition]/'completion.json'
        if sha(path) != record['completion_sha256'][condition]:
            raise ValueError('Evaluated model selection changed')
    for relative,digest in record['artifacts'].items():
        if sha(OUTPUT/relative) != digest:raise ValueError('Saved evaluation changed: '+relative)
    return record


def main():
    audit()
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        completed_report_matches()
        print('Existing verified CER20 evaluation preserved; inference was not rerun.');return
    for condition in CONDITIONS:validate_completion(condition)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use the repository venv.')
    rows = read_csv(DIRECTORY/'evaluation.csv')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    predictions = [];summaries = [];selections = {}
    for condition in CONDITIONS:
        folder = ROOT/'models'/MODELS[condition]
        completion = validate_completion(condition)
        processor = TrOCRProcessor.from_pretrained(folder/'best',local_files_only=True)
        model = configure_model(VisionEncoderDecoderModel.from_pretrained(folder/'best',local_files_only=True).float().to('cuda'),processor)
        outputs,summary = recognize(model,processor,rows,MODELS[condition])
        summary['selected_update_attempt'] = completion['selected_update_attempt']
        summary['selected_actual_optimizer_steps'] = completion['selected_actual_optimizer_steps']
        summary['target_met_on_development'] = summary['no_space_CER'] <= SETTINGS['target_no_space_CER']
        if summary['regions']!=39 or summary['no_space_N']!=662:raise ValueError('Evaluation scope changed')
        directory = OUTPUT/MODELS[condition];directory.mkdir()
        pages = defaultdict(list)
        for record in outputs:
            (directory/(record['region_id']+'.txt')).write_text(record['prediction'],encoding='utf-8')
            pages[record['page']].append(record['prediction'])
        for page,texts in pages.items():
            (directory/(Path(page).stem+'_roi_output.txt')).write_text('\n'.join(texts),encoding='utf-8')
        predictions.extend(outputs);summaries.append(summary)
        selections[condition] = completion
        print(f'{condition}: selected step {completion["selected_update_attempt"]}, development no-space CER {summary["no_space_CER"]:.4%}',flush=True)
        del model
        torch.cuda.empty_cache()
    write_csv(OUTPUT/'predictions.csv',predictions);write_csv(OUTPUT/'summary.csv',summaries)
    write_report(OUTPUT,predictions,summaries,rows)
    report_path = OUTPUT/'comparison.html'
    html = report_path.read_text(encoding='utf-8')
    html = html.replace('<h1>OCR 개발용 줄 영역 비교</h1>',
                        '<h1>CER20 후속 개발 비교</h1><p>검증 21줄로 선택한 모델의 결과입니다. '
                        '아래 39줄은 기존 개발 자료이며 새 독립 시험이 아닙니다. 인코더 마지막 두 블록·LayerNorm 적응, '
                        '약한 이미지 변형과 검증 선택은 다섯 조건 공통이며, Q2/Q3 교사 차이는 같은 설정 안에서 비교합니다.</p>')
    report_path.write_text(html,encoding='utf-8')
    lines = ['실제 필체 GAN 다섯 조건 OCR 개발 비교 결과','',
             '인코더 마지막 두 블록·LayerNorm 학습률 0.000001, 디코더 0.00002.','',
             '기존 개발 39개 영역. 새 작성자·독립 문헌 일반화 결과가 아닙니다.',
             '상태 선택에는 별도 검증 21줄만 사용했습니다. 공백 제외 CER 20% 이하는 목표입니다.','']
    for row in summaries:
        lines.append(f'{row["model"]}: 공백 포함 {row["strict_CER"]:.4%}, 공백 제외 {row["no_space_CER"]:.4%}, '
                     f'선택 시도 {row["selected_update_attempt"]}, 선택 시 실제 갱신 {row["selected_actual_optimizer_steps"]}, '
                     f'개발 목표 달성 {row["target_met_on_development"]}')
    lines += ['','원본 2,727장·문헌 학습 81줄·검증 21줄·공통 OCR 설정을 유지한 다섯 조건 비교다.',
              '네 GAN 조건의 생성 자료는 각각 157종·1,304장이다. Q2/Q3 교사 변경 효과는 이번 조건 간 비교로 해석한다.',
              '기존 102줄 학습·최종 상태 선택 실험과 자료 및 상태 선택 정책이 다르다.',
              'GAN 없음 대비 증강 효과와 대조 GAN 대비 개량 GAN의 차이를 각각 보고한다.',
              '숫자를 확인하기 전 논문 HWP나 발표 성과 수치를 자동 변경하지 않는다.']
    (OUTPUT/'평가결과.txt').write_text('\n'.join(lines),encoding='utf-8')
    artifact_paths = [p for p in OUTPUT.rglob('*') if p.is_file()]
    write_json(OUTPUT/'verification.json',{
        'protocol_sha256':sha(DIRECTORY/'protocol.json'),
        'evaluation_manifest_sha256':sha(DIRECTORY/'evaluation.csv'),
        'completion_sha256':{c:sha(ROOT/'models'/MODELS[c]/'completion.json') for c in CONDITIONS},
        'artifacts':{p.relative_to(OUTPUT).as_posix():sha(p) for p in artifact_paths},
        'models':list(MODELS.values()),'predictions':len(predictions),'regions_per_condition':39,
        'scope':'Same repeated development pages; no new independent generalization claim.',
    })
    completed_report_matches()
    print('CER20 comparison complete. Open outputs/ocr_real_gan/comparison.html',flush=True)


if __name__ == '__main__':main()
