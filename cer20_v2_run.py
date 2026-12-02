"""Preflight or user-run sequential training and one-time held development evaluation."""

import argparse
import json
import subprocess
import sys

import torch
from transformers import TrOCRProcessor

from src.ocr.content_train import GlyphDataset
from src.ocr.cer20_v2_protocol import ROOT,DIRECTORY,INITIAL,CONDITIONS,MODELS,SETTINGS,audit,write_json
from src.ocr.cer20_v2_runtime import WeakAugmentation
from src.ocr.cer20_v2_train import validate_completion


def preflight():
    protocol = audit()
    processor = TrOCRProcessor.from_pretrained(INITIAL,local_files_only=True)
    checks = {}
    for condition in CONDITIONS:
        dataset = GlyphDataset(DIRECTORY/(condition+'.csv'),processor,128,include_source=True)
        for index in [0,len(dataset)-1]:
            sample = dataset[index]
            if sample['pixel_values'].shape != (3,384,384) or sample['labels'].shape != (128,):
                raise ValueError('OCR input shape differs from existing protocol')
        checks[condition] = {'images':len(dataset),'historical':sum(r['source']=='historical' for r in dataset.rows)}
        output = ROOT/'models'/MODELS[condition]
        if output.exists() and any(output.iterdir()):
            if not (output/'completion.json').is_file():
                raise FileExistsError('Incomplete run preserved; automatic restart/overwrite is disabled: '+str(output))
            validate_completion(condition)
    validation = GlyphDataset(DIRECTORY/'validation.csv',processor,128)
    if len(validation)!=21:raise ValueError('Expected 21 validation rows')
    recipe = WeakAugmentation()
    for _ in range(16000):recipe.next_parameters()
    result = {'variant':'CER20_v2_partial_encoder','conditions':checks,'validation_lines':len(validation),'evaluation_regions':39,
              'cuda_available':torch.cuda.is_available(),'training_executed':False,
              'augmentation_parameter_sha256':recipe.digest.hexdigest(),
              'settings':SETTINGS,'scope':protocol['scope']}
    folder = ROOT/'outputs/ocr_cer20_v2_preparation';folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'input_check.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    result = preflight()
    if args.check_only:
        print('Preflight complete. No optimizer, backward pass or training executed.',flush=True);return
    if not result['cuda_available']:raise RuntimeError('CUDA unavailable. Check the repository .venv.')
    for condition in CONDITIONS:
        folder = ROOT/'models'/MODELS[condition]
        if (folder/'completion.json').exists():
            validate_completion(condition)
            print('Preserving verified completed condition: '+condition,flush=True);continue
        command = [sys.executable,'-X','utf8','-m','src.ocr.cer20_v2_train','--condition',condition]
        subprocess.run(command,cwd=ROOT,check=True)
        validate_completion(condition)
    subprocess.run([sys.executable,'-X','utf8','-m','src.ocr.cer20_v2_evaluate'],cwd=ROOT,check=True)
    print('All four CER20 V2 runs and development comparison completed.',flush=True)


if __name__ == '__main__':main()
