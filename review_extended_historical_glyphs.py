"""Review only unresolved historical glyph candidates; never copy GAN inputs."""

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image,ImageDraw,ImageTk
from src.gan.review_store import ReviewStore

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'data/historical/glyph_candidates_expanded'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_store(store):
    preparation=json.loads((FOLDER/'preparation.json').read_text(encoding='utf-8'))
    eligible=set(preparation['eligible_character_counts'])
    if len(eligible)!=221 or eligible & set(preparation['original_GAN_labels']):
        raise ValueError('확장 글자 범위가 기존 GAN 라벨과 겹치거나 바뀌었습니다.')
    if any(row['character'] not in eligible for row in store.rows):
        raise ValueError('승인한 학습 출처 확장 글자 범위를 벗어났습니다.')
    manifest=ROOT/'data/manifests/ocr/cer20_v2/no_gan.csv'
    if sha(manifest)!=preparation['source_manifest_sha256']:
        raise ValueError('학습 목록이 바뀌었습니다. 기존 후보와 섞지 마세요.')
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        sources={r['image_path']:r for r in csv.DictReader(stream) if r['source']=='historical'}
    if len(sources)!=81 or set(sources)!=set(preparation['source_images']):
        raise ValueError('학습 81줄만 후보 출처로 사용할 수 있습니다.')
    if set(store.by_path)!=set(preparation['candidate_images']):
        raise ValueError('후보 파일 목록이 바뀌었습니다.')
    source_order={relative:index for index,relative in enumerate(sources)}
    canonical=sorted(store.rows,key=lambda r:(source_order.get(r['source_line_path'],-1),int(r['text_index'])))
    if [r['candidate_id'] for r in store.rows]!=[r['candidate_id'] for r in canonical]:
        raise ValueError('후보 순서가 접촉시트의 순서와 다릅니다.')
    originals={}
    for relative,source in sources.items():
        if sha(ROOT/relative)!=source['file_sha256'] or source['file_sha256']!=preparation['source_images'][relative]:
            raise ValueError('원문 이미지 해시가 바뀌었습니다.')
        with Image.open(ROOT/relative) as image:originals[relative]=image.convert('RGB')
    for row in store.rows:
        path=(ROOT/row['image_path']).resolve()
        if not path.is_relative_to((FOLDER/'images').resolve()):raise ValueError('후보 경로 오류')
        if sha(path)!=row['file_sha256'] or row['file_sha256']!=preparation['candidate_images'][row['image_path']]:
            raise ValueError('후보 이미지가 바뀌었습니다.')
        source=sources.get(row['source_line_path'])
        if source is None or source['label']!=row['source_line_text'] or source['file_sha256']!=row['source_line_sha256']:
            raise ValueError('출처·전사 정보가 바뀌었습니다.')
        if unicodedata.normalize('NFC',source['label']).strip()[int(row['text_index'])]!=row['character']:
            raise ValueError('후보 라벨이 원문 위치와 다릅니다.')
        bbox=json.loads(row['bbox']);original=originals[row['source_line_path']]
        if not (len(bbox)==4 and 0<=bbox[0]<bbox[2]<=original.width and 0<=bbox[1]<bbox[3]<=original.height):
            raise ValueError('후보 좌표가 원문 밖에 있습니다.')
        with Image.open(path) as crop:
            if crop.convert('RGB').tobytes()!=original.crop(bbox).tobytes():
                raise ValueError('후보는 기록된 원문 좌표의 그대로인 잘라내기여야 합니다.')
    return preparation


def pending_rows(store):return [r for r in store.rows if r['decision']=='미검수']


def set_decision(store,row,decision,note,reviewer):
    if decision not in {'사용','제외','미검수'}:raise ValueError('판정 오류')
    old={k:row[k] for k in ['decision','review_note','review_source']}
    row.update(decision=decision,review_note=note,review_source=reviewer)
    try:store._save()
    except Exception:
        row.update(old);raise
    return old


def write_progress(store):
    counts=Counter(r['decision'] for r in store.rows)
    accepted=[r for r in store.rows if r['decision']=='사용']
    copied=0
    for row in accepted:
        target=ROOT/'data/input'/row['character']/('historical_'+row['candidate_id']+'.png')
        if target.is_file() and sha(target)==row['file_sha256']:
            copied+=1
    progress={'candidates':len(store.rows),'decisions':dict(counts),
              'accepted_candidate_classes':len({r['character'] for r in accepted}),
              'accepted_candidate_count':len(accepted),'review_csv_sha256':store.digest,
              'scope':'Reviewed crop provenance; agent visual decisions are not independent human gold.',
              'copied_to_input':copied,'gan_training_executed':False}
    (FOLDER/'review_progress.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2),encoding='utf-8')
    return progress


def gui(store):
    import tkinter as tk
    from tkinter import ttk,messagebox

    class ReviewWindow:
        def __init__(self):
            self.window=tk.Tk();self.window.title('실제 손글씨 글자 후보 검수')
            self.window.geometry('1180x820');self.index=0;self.history=[];self.images=[]
            self.title=tk.StringVar();self.status=tk.StringVar();self.text=tk.StringVar()
            ttk.Label(self.window,textvariable=self.title,font=('맑은 고딕',20,'bold')).pack(pady=10)
            ttk.Label(self.window,text='맞는 글자이면 사용, 다르거나 잘렸으면 제외하세요. 사진 파일은 삭제하지 않습니다.').pack()
            self.crop=tk.Label(self.window,bg='white',width=35,height=15);self.crop.pack(pady=8)
            ttk.Label(self.window,textvariable=self.text,font=('맑은 고딕',12),wraplength=1100).pack(pady=8)
            self.source=tk.Label(self.window,bg='white');self.source.pack(pady=8)
            controls=ttk.Frame(self.window);controls.pack(pady=15)
            ttk.Button(controls,text='이 글자가 맞음 [Space]',command=lambda:self.decide('사용')).pack(side='left',padx=6)
            ttk.Button(controls,text='다르거나 잘림 [Delete]',command=lambda:self.decide('제외')).pack(side='left',padx=6)
            ttk.Button(controls,text='보류 후 다음 [→]',command=self.skip).pack(side='left',padx=6)
            ttk.Button(controls,text='되돌리기 [Ctrl+Z]',command=self.undo).pack(side='left',padx=6)
            ttk.Label(self.window,textvariable=self.status).pack(pady=8)
            ttk.Button(self.window,text='저장하고 종료',command=self.close).pack()
            def accept_key(event):
                self.decide('사용');return 'break'
            self.window.bind('<space>',accept_key)
            for button in controls.winfo_children():
                button.bind('<KeyPress-space>',accept_key)
                button.bind('<KeyRelease-space>',lambda event:'break')
            self.window.bind('<Delete>',lambda event:self.decide('제외'))
            self.window.bind('<Right>',lambda event:self.skip())
            self.window.bind('<Control-z>',lambda event:self.undo())
            self.window.protocol('WM_DELETE_WINDOW',self.close);self.render()

        def render(self):
            queue=pending_rows(store);progress=write_progress(store)
            self.status.set(f'사용 후보 {progress["accepted_candidate_count"]}장 · 제외 {progress["decisions"].get("제외",0)}장 · 남은 검수 {len(queue)}장')
            if not queue:
                self.row=None;self.title.set('미검수 항목이 없습니다. 판정은 저장됐습니다.')
                self.crop.configure(image='',width=35,height=15);self.source.configure(image='')
                self.text.set(f'확정 후보 중 data/input에 동일 픽셀로 반영된 사진: {progress["copied_to_input"]}장. 이 검수 도구는 학습을 실행하지 않습니다.');return
            self.index%=len(queue);self.row=queue[self.index]
            self.title.set(f'목표 글자: {self.row["character"]}  |  {self.row["candidate_id"]}')
            self.text.set('원문 정답: '+self.row['source_line_text']+'\n빨간 테두리가 현재 잘린 위치입니다.')
            with Image.open(ROOT/self.row['image_path']) as image:
                display=image.convert('RGB');scale=min(240/display.width,220/display.height)
                display=display.resize((max(1,round(display.width*scale)),max(1,round(display.height*scale))))
            with Image.open(ROOT/self.row['source_line_path']) as image:
                context=image.convert('RGB');ImageDraw.Draw(context).rectangle(json.loads(self.row['bbox']),outline='red',width=2)
                scale=min(1100/context.width,160/context.height)
                context=context.resize((round(context.width*scale),round(context.height*scale)))
            self.images=[ImageTk.PhotoImage(display),ImageTk.PhotoImage(context)]
            self.crop.configure(image=self.images[0],width=260,height=230)
            self.source.configure(image=self.images[1])

        def decide(self,decision):
            if self.row is None:return
            try:
                old=set_decision(store,self.row,decision,'[사람 확인] '+('목표 글자·경계 사용 후보' if decision=='사용' else '다른 글자·경계 불명확으로 제외'),'human_visual_review')
                self.history.append((self.row,old));self.render()
            except Exception as error:messagebox.showerror('저장 실패',str(error))

        def skip(self):self.index+=1;self.render()

        def undo(self):
            if not self.history:return
            row,old=self.history.pop()
            try:set_decision(store,row,old['decision'],old['review_note'],old['review_source']);self.render()
            except Exception as error:messagebox.showerror('되돌리기 실패',str(error))

        def close(self):write_progress(store);self.window.destroy()

    app=ReviewWindow();app.window.mainloop()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--summary',action='store_true');args=parser.parse_args()
    store=ReviewStore(FOLDER/'review.csv');verify_store(store)
    if args.summary:print(json.dumps(write_progress(store),ensure_ascii=False,indent=2))
    else:gui(store)


if __name__=='__main__':main()
