"""Propose glyph crops from the approved 81 training lines, never held-out pages.

Transcript-guided boundaries are hypotheses. No crop is auto-approved or copied
to data/input. Visual decisions are recorded separately in review.csv.
"""

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from src.ocr.cer20_v2_protocol import ROOT,DIRECTORY,read_csv,write_csv,write_json,sha

OUTPUT = ROOT/'data/historical/glyph_candidates'
FONT = 'C:/Windows/Fonts/malgun.ttf'


def approved_sources():
    rows = [r for r in read_csv(DIRECTORY/'no_gan.csv') if r['source']=='historical']
    validation = read_csv(DIRECTORY/'validation.csv')
    evaluation = read_csv(DIRECTORY/'evaluation.csv')
    if len(rows)!=81:raise ValueError('Expected the frozen 81 training lines')
    forbidden_paths = {r['image_path'] for r in validation+evaluation}
    forbidden_hashes = {r.get('file_sha256',r.get('sha256')) for r in validation+evaluation}
    forbidden_pages = {Path(r['image_path']).stem.split('_line')[0] for r in validation+evaluation}
    for row in rows:
        if (row['image_path'] in forbidden_paths or row['file_sha256'] in forbidden_hashes or
                Path(row['image_path']).stem.split('_line')[0] in forbidden_pages):
            raise ValueError('Held-out line/page cannot provide glyphs')
        if sha(ROOT/row['image_path'])!=row['file_sha256']:
            raise ValueError('Historical source changed')
    labels = {r['character'] for r in read_csv(ROOT/'data/manifests/gan_b3c_clean.csv')}
    if len(labels)!=185:raise ValueError('Expected the unchanged 185 GAN labels')
    return rows,labels


def ink_mask(image,text=''):
    gray = np.array(image.convert('L'))
    histogram = np.bincount(gray.ravel(),minlength=256).astype(float)
    probability = histogram/max(1,histogram.sum())
    weights = np.cumsum(probability);means = np.cumsum(probability*np.arange(256))
    variance = (means[-1]*weights-means)**2/np.maximum(weights*(1-weights),1e-12)
    threshold = int(np.clip(np.argmax(variance),100,210))
    mask = gray<threshold
    rgb = np.array(image.convert('RGB')).astype(np.int16)
    red_annotation = (rgb[:,:,0]-rgb[:,:,1]>25) & (rgb[:,:,0]-rgb[:,:,2]>25)
    mask &= ~red_annotation
    padded = np.pad(mask,1)
    neighbours = sum(padded[y:y+mask.shape[0],x:x+mask.shape[1]].astype(np.uint8)
                     for y in range(3) for x in range(3))
    mask &= neighbours>=2
    if mask.sum()<8:raise ValueError('Blank or near-blank source')
    # Ignore isolated fragments of adjacent rows without changing stored pixels.
    ys,_ = np.nonzero(mask)
    top,bottom = np.quantile(ys,[.035,.965])
    pad = max(3,round((bottom-top)*.15))
    y0=max(0,int(top)-pad);y1=min(mask.shape[0],int(bottom)+pad+1)
    mask[:y0] = False;mask[y1:] = False
    ys,xs = np.nonzero(mask)
    strong = np.flatnonzero(mask.sum(0)>=max(5,(y1-y0)*.14))
    if not len(strong):raise ValueError('No reliable text body')
    x0=max(0,int(strong[0])-3);x1=min(mask.shape[1],int(strong[-1])+4)
    if text and unicodedata.category(text[-1]).startswith('P'):
        nearby=np.flatnonzero(mask[:,x1:min(mask.shape[1],x1+round((y1-y0)*.8))].any(0))
        if len(nearby):x1+=int(nearby[-1])+1
    if text and unicodedata.category(text[0]).startswith('P'):
        start=max(0,x0-round((y1-y0)*.8))
        nearby=np.flatnonzero(mask[:,start:x0].any(0))
        if len(nearby):x0=start+int(nearby[0])
    mask[:,:x0]=False;mask[:,x1:]=False
    ys,xs = np.nonzero(mask)
    return mask,(int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1)


def width_units(char):
    if char.isspace():return .4
    if unicodedata.category(char).startswith('P'):return .28
    if char.isascii():return .6
    return 1.


def propose_boundaries(image,text):
    text = unicodedata.normalize('NFC',text).strip()
    mask,(left,top,right,bottom) = ink_mask(image,text)
    projection = mask[top:bottom,left:right].sum(0).astype(float)
    width = right-left;height = bottom-top
    units = np.array([width_units(c) for c in text])
    cell = width/units.sum()
    minimum = np.array([0 if c.isspace() else max(1,int(cell*u*.5)) for c,u in zip(text,units)])
    maximum = np.array([max(2,int(cell*(1.2 if c.isspace() else u*1.8))) for c,u in zip(text,units)])
    minimum_prefix = np.cumsum(minimum);maximum_prefix = np.cumsum(maximum)
    minimum_remaining = minimum.sum()-minimum_prefix
    maximum_remaining = maximum.sum()-maximum_prefix
    ink = np.r_[0,np.cumsum(projection)]
    cut_cost = np.zeros(width+1)
    for x in range(1,width):
        cut_cost[x] = 7*projection[max(0,x-1):min(width,x+2)].mean()/max(1,height)
    costs = np.full(width+1,np.inf);costs[0] = 0
    parents = np.full((len(text),width+1),-1,dtype=np.int32)
    ideal = np.cumsum(units)*cell
    for index,(char,u) in enumerate(zip(text,units)):
        next_costs = np.full(width+1,np.inf)
        lo = max(int(minimum_prefix[index]),int(width-maximum_remaining[index]),int(ideal[index]-3*cell),0)
        hi = min(int(maximum_prefix[index]),int(width-minimum_remaining[index]),int(ideal[index]+3*cell),width)
        if index==len(text)-1:lo=hi=width
        for end in range(lo,hi+1):
            starts = np.arange(max(0,end-maximum[index]),end-minimum[index]+1,dtype=int)
            if not len(starts):continue
            widths = end-starts
            area = ink[end]-ink[starts]
            expected = max(1,cell*u)
            width_cost = ((widths-expected)/expected)**2*(.2 if char.isspace() else 2.4)
            density = area/np.maximum(1,widths*height)
            content_cost = density*22 if char.isspace() else np.maximum(0,.012-density)*300
            candidates = costs[starts]+width_cost+content_cost+cut_cost[end]
            best = int(np.argmin(candidates))
            if np.isfinite(candidates[best]):
                next_costs[end] = candidates[best];parents[index,end] = starts[best]
        costs = next_costs
    if not np.isfinite(costs[width]):raise ValueError('No feasible transcript alignment')
    cuts = [width];end = width
    for index in range(len(text)-1,-1,-1):
        end = int(parents[index,end]);cuts.append(end)
    cuts.reverse()
    if cuts[0]!=0:raise ValueError('Alignment does not cover source')
    tokens=[]
    for index,char in enumerate(text):
        x0=left+cuts[index];x1=left+cuts[index+1]
        token = {'char':char,'text_index':index,'span':[x0,x1],'bbox':None}
        if not char.isspace() and x1>x0:
            ys,xs = np.nonzero(mask[:,x0:x1])
            if len(xs):
                token['bbox']=[max(x0,int(xs.min())+x0-2),max(0,int(ys.min())-2),
                               min(x1,int(xs.max())+x0+3),min(image.height,int(ys.max())+3)]
        tokens.append(token)
    return tokens,{'normalized_cost':float(costs[width]/max(1,len(text))),
                   'estimated_cell':float(cell),'ink_bounds':[left,top,right,bottom]}


def contact_sheets(rows,folder):
    folder.mkdir(parents=True,exist_ok=True)
    font = ImageFont.truetype(FONT,17);small = ImageFont.truetype(FONT,12)
    for start in range(0,len(rows),36):
        chunk=rows[start:start+36]
        canvas=Image.new('RGB',(1200,math.ceil(len(chunk)/6)*165),'#e5e7eb')
        draw=ImageDraw.Draw(canvas)
        for index,row in enumerate(chunk):
            x=(index%6)*200;y=(index//6)*165
            draw.rectangle((x+3,y+3,x+196,y+160),fill='white')
            draw.text((x+8,y+5),row['character'],font=font,fill='#125f69')
            draw.text((x+35,y+7),row['candidate_id'].replace('page','p').replace('_line','l').replace('_c','c'),font=small,fill='black')
            with Image.open(ROOT/row['image_path']) as image:
                scale=min(150/image.width,112/image.height)
                display=image.convert('RGB').resize((max(1,round(image.width*scale)),max(1,round(image.height*scale))))
            canvas.paste(display,(x+(200-display.width)//2,y+32))
        canvas.save(folder/f'{start//36+1:02d}.png')


def line_sheet(image,text,tokens,path):
    scale=min(2,1500/image.width)
    display=image.convert('RGB').resize((round(image.width*scale),round(image.height*scale)))
    canvas=Image.new('RGB',(max(1200,display.width+30),display.height+90),'white')
    canvas.paste(display,(15,65))
    draw=ImageDraw.Draw(canvas);font=ImageFont.truetype(FONT,16)
    draw.text((15,4),text,font=font,fill='black')
    for token in tokens:
        if token['char'].isspace():continue
        x0,x1=token['span'];xx=15+round(x0*scale)
        draw.text((xx,36),token['char'],font=font,fill='#125f69')
        draw.line((xx,62,xx,65+display.height),fill='#1f9c87',width=1)
    canvas.save(path)


def prepare(pilot=False):
    if (OUTPUT/'review.csv').exists():raise FileExistsError('Existing candidate review must be preserved')
    sources,labels=approved_sources()
    active=sources[:6] if pilot else sources
    folder=OUTPUT/'pilot' if pilot else OUTPUT
    folder.mkdir(parents=True,exist_ok=True)
    images=folder/'images';images.mkdir(exist_ok=True)
    overlays=folder/'line_alignment';overlays.mkdir(exist_ok=True)
    candidates=[];alignments=[];failures=[]
    for source in active:
        line_id=Path(source['image_path']).stem
        with Image.open(ROOT/source['image_path']) as original:
            original=original.convert('RGB')
            try:tokens,metrics=propose_boundaries(original,source['label'])
            except ValueError as exc:
                failures.append({'line_id':line_id,'reason':str(exc)});continue
            for token in tokens:
                if token['char'] not in labels or token['bbox'] is None:continue
                candidate_id=f'{line_id}_c{token["text_index"]+1:02d}'
                image_path=images/(candidate_id+'.png')
                original.crop(token['bbox']).save(image_path)
                candidates.append({'candidate_id':candidate_id,'image_path':image_path.relative_to(ROOT).as_posix(),
                    'model':'historical_glyph_candidate','character':token['char'],'decision':'미검수','review_note':'',
                    'file_sha256':sha(image_path),'source_line_path':source['image_path'],
                    'source_line_sha256':source['file_sha256'],'source_line_text':source['label'],
                    'source_page':line_id.split('_line')[0],'text_index':token['text_index'],
                    'bbox':json.dumps(token['bbox']),'segmentation_cost':metrics['normalized_cost'],
                    'label_provenance':'Transcript-guided positional hypothesis; requires visual verification',
                    'review_source':'pending'})
            line_sheet(original,source['label'],tokens,overlays/(line_id+'.png'))
            alignments.append({'line_id':line_id,'source':source,**metrics,'tokens':tokens})
    contact_sheets(candidates,folder/'contact_sheets')
    write_json(folder/'alignment.json',{'rows':alignments,'failures':failures})
    if not pilot:
        write_csv(folder/'review.csv',candidates)
        write_json(folder/'preparation.json',{'scope':'Candidates only; not GAN inputs or human gold',
            'training_lines':len(sources),'candidates':len(candidates),'characters':len({r['character'] for r in candidates}),
            'source_manifest_sha256':sha(DIRECTORY/'no_gan.csv'),
            'validation_manifest_sha256':sha(DIRECTORY/'validation.csv'),
            'evaluation_manifest_sha256':sha(DIRECTORY/'evaluation.csv'),
            'segmentation_code_sha256':sha(Path(__file__)),'failures':failures,
            'source_images':{r['image_path']:r['file_sha256'] for r in sources},
            'candidate_images':{r['image_path']:r['file_sha256'] for r in candidates}})
    print(json.dumps({'pilot':pilot,'lines':len(active),'candidates':len(candidates),
                      'classes':len({r['character'] for r in candidates}),'failures':failures},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true')
    prepare(pilot=parser.parse_args().pilot)
