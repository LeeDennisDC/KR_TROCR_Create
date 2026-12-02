"""Apply recorded agent sheet decisions once, retaining only ambiguous cases for users."""

import json
from collections import Counter

from src.gan.review_store import ReviewStore
from src.ocr.review_extended_historical_glyphs import FOLDER,ROOT,verify_store,write_progress,sha


def main():
    store=ReviewStore(FOLDER/'review.csv');verify_store(store)
    before_digest=store.digest
    if any(r['decision']!='미검수' or r['review_source']!='pending' for r in store.rows):
        raise ValueError('Preserve existing decisions; agent review is a one-time transaction')
    instructions=json.loads((FOLDER/'agent_visual_review.json').read_text(encoding='utf-8'))
    if set(instructions['sheets'])!={str(i+1) for i in range((len(store.rows)+35)//36)}:raise ValueError('All contact sheets must be reviewed')
    for sheet,choices in instructions['sheets'].items():
        size=min(36,len(store.rows)-(int(sheet)-1)*36)
        if set(choices['accept']) & set(choices['pending']):raise ValueError('Review choices overlap')
        if any(i<1 or i>size for i in choices['accept']+choices['pending']):raise ValueError('Review index out of range')
    proof=[]
    for index,row in enumerate(store.rows):
        sheet=str(index//36+1);position=index%36+1;choices=instructions['sheets'][sheet]
        if position in choices['accept']:
            decision='사용';note='[에이전트 시각확인] 접촉시트에서 목표 자형·경계를 확인한 사용 후보. 독립 사람 정답 아님.';reviewer='agent_visual_review'
        elif position in choices['pending']:
            decision='미검수';note='[판단보류] 형태 또는 경계가 애매하여 원문과 함께 사람 확인 필요.';reviewer='pending_human'
        else:
            decision='제외';note='[에이전트 보수적 제외] 잘림·주변 획 혼입·라벨 자형 불명확으로 학습 후보에서 제외.';reviewer='agent_visual_review'
        row.update(decision=decision,review_note=note,review_source=reviewer)
        proof.append({'candidate_id':row['candidate_id'],'decision':decision,'review_source':reviewer})
    store._save();verify_store(store)
    progress=write_progress(store)
    record={'scope':'Agent visual inspection; not independent human ground truth; candidates only',
            'instructions_sha256':sha(FOLDER/'agent_visual_review.json'),
            'contact_sheets':{p.relative_to(FOLDER).as_posix():sha(p) for p in (FOLDER/'contact_sheets').glob('*.png')},
            'initial_review_csv_sha256':before_digest,'agent_review_csv_sha256':store.digest,
            'decisions':proof,'counts':progress}
    (FOLDER/'agent_review_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(progress,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
