"""Read-only recognition diagnosis on previously trained historical lines.

This is a training-set fit check, never an independent validation or test score.
No optimizer is created and no checkpoint, label, or prior result is changed.
"""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.ocr.content_train import encode_label
from src.ocr.evaluate import edit_counts, normalize

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'models/ocr_b3c_clean'
MANIFEST = ROOT / 'data/manifests/ocr/b3c_common/b3c.csv'
OUT = ROOT / 'outputs/ocr_cer20_diagnosis'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError('Preserve the existing diagnosis before rerunning')
    config = json.loads((MODEL/'experiment_config.json').read_text(encoding='utf-8'))
    assert sha(MANIFEST) == config['manifest_sha256']
    with MANIFEST.open(encoding='utf-8-sig',newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['source'] == 'historical']
    assert len(rows) == 102
    line_root = (ROOT/'data/historical/lines').resolve()
    for row in rows:
        image = (ROOT/row['image_path']).resolve()
        assert image.is_relative_to(line_root)
        assert sha(image) == row['file_sha256']
    protected = {str(p.relative_to(ROOT)):sha(p) for p in [MANIFEST,*MODEL.glob('*.safetensors')]}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    processor = TrOCRProcessor.from_pretrained(MODEL,local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL,local_files_only=True)
    model = model.to(device=device,dtype=dtype).eval().requires_grad_(False)
    model.generation_config.max_length = None
    OUT.mkdir(parents=True,exist_ok=True)
    predictions = [];totals = defaultdict(int)
    loss_sum = 0.0
    for index,row in enumerate(rows,1):
        with Image.open(ROOT/row['image_path']) as image:
            pixels = processor(images=image.convert('RGB'),return_tensors='pt').pixel_values.to(device=device,dtype=dtype)
        labels = torch.tensor([encode_label(processor.tokenizer,row['label'],128)],device=device)
        with torch.inference_mode():
            output = model(pixel_values=pixels,labels=labels)
            valid = labels != -100
            totals['teacher_forced_tokens'] += int(valid.sum().item())
            totals['teacher_forced_correct'] += int(((output.logits.argmax(-1) == labels) & valid).sum().item())
            loss_sum += output.loss.item()
            del output
            tokens = model.generate(pixels,max_new_tokens=128,do_sample=False,num_beams=1)
        prediction = normalize(processor.batch_decode(tokens,skip_special_tokens=True)[0])
        record = {'region_id':Path(row['image_path']).stem,'image_path':row['image_path'],
                  'reference':row['label'],'prediction':prediction,
                  'truncated':tokens[0,-1].item() != model.generation_config.eos_token_id}
        for prefix,no_space in [('strict',False),('no_space',True)]:
            reference = normalize(row['label'],no_space)
            actual = normalize(prediction,no_space)
            s,d,i = edit_counts(reference,actual)
            record.update({prefix+'_S':s,prefix+'_D':d,prefix+'_I':i,prefix+'_N':len(reference),
                           prefix+'_CER':(s+d+i)/len(reference)})
            for key,value in [('S',s),('D',d),('I',i),('N',len(reference))]:
                totals[prefix+'_'+key] += value
        totals['exact_lines'] += int(normalize(row['label']) == prediction)
        totals['truncated_lines'] += int(record['truncated'])
        predictions.append(record)
        if index == 1 or index % 10 == 0 or index == len(rows):
            print(f'Training-set diagnosis {index}/{len(rows)}',flush=True)
    with (OUT/'training_predictions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(predictions[0]))
        writer.writeheader();writer.writerows(predictions)
    summary = {'scope':'Previously trained 102 lines; training fit diagnosis, not validation/test',
               'model':'ocr_b3c_clean','lines':len(rows),'device':device,'dtype':str(dtype),
               'teacher_forced_mean_sample_loss':loss_sum/len(rows),
               'teacher_forced_token_accuracy':totals['teacher_forced_correct']/totals['teacher_forced_tokens'],
               'exact_lines':totals['exact_lines'],'truncated_lines':totals['truncated_lines'],
               'counts':dict(totals),'protected_files':protected,
               'diagnostic_code_sha256':sha(Path(__file__))}
    for prefix in ['strict','no_space']:
        summary[prefix+'_CER'] = sum(totals[prefix+'_'+k] for k in ['S','D','I'])/totals[prefix+'_N']
    for path,digest in protected.items():
        assert sha(ROOT/path) == digest,'Checkpoint or source changed'
    (OUT/'training_fit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['counts','protected_files']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
