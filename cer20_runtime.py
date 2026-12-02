"""Deterministic weak augmentation and selection-only OCR recognition."""

import hashlib
import json
import random
import unicodedata
from pathlib import Path

import torch
from PIL import Image, ImageEnhance

from src.ocr import content_train
from src.ocr.cer20_protocol import ROOT, SETTINGS
from src.ocr.evaluate import edit_counts, normalize


class WeakAugmentation:
    def __init__(self, seed=4060):
        self.rng = random.Random(f'{seed}:cer20:weak-images')
        self.count = 0
        self.digest = hashlib.sha256()

    def next_parameters(self):
        # Draw every parameter for every position, even if its transform is off.
        # Historical positions therefore get identical recipes in all four arms.
        parameters = {
            'rotate':self.rng.random() < SETTINGS['rotation_probability'],
            'angle':self.rng.uniform(-SETTINGS['rotation_degrees'],SETTINGS['rotation_degrees']),
            'contrast':self.rng.random() < SETTINGS['contrast_probability'],
            'factor':self.rng.uniform(SETTINGS['contrast_min'],SETTINGS['contrast_max']),
        }
        self.digest.update((json.dumps(parameters,sort_keys=True,separators=(',',':'))+'\n').encode())
        self.count += 1
        return parameters

    @staticmethod
    def apply(image, parameters):
        result = image.convert('RGB')
        if parameters['rotate']:
            result = result.rotate(parameters['angle'],resample=Image.Resampling.BICUBIC,
                                   expand=True,fillcolor=(255,255,255))
        if parameters['contrast']:
            result = ImageEnhance.Contrast(result).enhance(parameters['factor'])
        return result


class AugmentedTrainingDataset(content_train.GlyphDataset):
    def __init__(self, manifest, processor, augmentation_writer):
        super().__init__(manifest,processor,128,include_source=True)
        self.augmentation = WeakAugmentation(SETTINGS['seed'])
        self.augmentation_writer = augmentation_writer

    def __getitem__(self,index):
        parameters = self.augmentation.next_parameters()
        with Image.open(ROOT/self.rows[index]['image_path']) as image:
            augmented = self.augmentation.apply(image,parameters)
            pixels = self.processor(images=augmented,return_tensors='pt').pixel_values[0]
        self.augmentation_writer.writerow({
            'sample_position':self.augmentation.count,
            'image_path':self.rows[index]['image_path'],**parameters,
        })
        return {'pixel_values':pixels,'labels':self.labels[index],
                'is_historical':torch.tensor(self.rows[index]['source']=='historical'),
                'sample_index':torch.tensor(index)}


def prediction_record(model_name,row,prediction,truncated):
    reference = row.get('label',row.get('text'))
    if not reference or not normalize(reference,True):
        raise ValueError('Empty reference cannot be scored')
    record = {'model':model_name,'region_id':row.get('region_id') or Path(row['image_path']).stem,
              'image_path':row['image_path'],'page':row.get('page',''),
              'reference':reference,'prediction':prediction,'truncated':truncated}
    for prefix,no_space in [('strict',False),('no_space',True)]:
        expected = normalize(reference,no_space);actual = normalize(prediction,no_space)
        s,d,i = edit_counts(expected,actual)
        record.update({prefix+'_S':s,prefix+'_D':d,prefix+'_I':i,prefix+'_N':len(expected),
                       prefix+'_CER':(s+d+i)/len(expected)})
    return record


def summarize(records,model_name):
    if not records:raise ValueError('Cannot summarize empty recognition results')
    result = {'model':model_name,'regions':len(records),
              'exact_match_regions':sum(normalize(r['reference'])==normalize(r['prediction']) for r in records),
              'truncated_regions':sum(r['truncated'] for r in records)}
    for prefix in ['strict','no_space']:
        for key in ['S','D','I','N']:
            result[prefix+'_'+key] = sum(r[prefix+'_'+key] for r in records)
        result[prefix+'_errors'] = sum(result[prefix+'_'+key] for key in ['S','D','I'])
        result[prefix+'_CER'] = result[prefix+'_errors']/result[prefix+'_N']
    return result


def recognize(model,processor,rows,model_name):
    """Same unaugmented greedy recognition for validation and held development."""
    parameter = next(model.parameters());device = parameter.device
    was_training = model.training
    old_cache = model.decoder.config.use_cache
    records = []
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    try:
        model.eval();model.decoder.config.use_cache = True
        with torch.random.fork_rng(devices=cuda_devices),torch.inference_mode():
            for row in rows:
                with Image.open(ROOT/row['image_path']) as image:
                    pixels = processor(images=image.convert('RGB'),return_tensors='pt').pixel_values.to(device)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    tokens = model.generate(pixels,max_new_tokens=128,do_sample=False,num_beams=1,use_cache=True)
                text = unicodedata.normalize('NFC',processor.batch_decode(tokens,skip_special_tokens=True)[0])
                truncated = tokens[0,-1].item() != model.generation_config.eos_token_id
                records.append(prediction_record(model_name,row,text,truncated))
    finally:
        model.decoder.config.use_cache = old_cache
        model.train(was_training)
        if was_training:model.encoder.eval()
    return records,summarize(records,model_name)


def should_select(candidate_errors,best_errors):
    # A fixed validation denominator allows exact integer comparison and stable
    # earliest-step ties. Held evaluation never participates in this decision.
    return best_errors is None or candidate_errors < best_errors


def configure_model(model,processor):
    for config in (model.config,model.generation_config):
        config.decoder_start_token_id = processor.tokenizer.cls_token_id
        config.eos_token_id = processor.tokenizer.sep_token_id
        config.pad_token_id = processor.tokenizer.pad_token_id
    model.generation_config.max_length = None
    model.encoder.requires_grad_(False)
    return model
