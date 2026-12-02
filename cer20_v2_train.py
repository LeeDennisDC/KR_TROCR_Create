"""User-run CER20 pilot: fresh initialization, weak augmentation, validation selection."""

import argparse
import csv
import hashlib
import json
import random

import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from src.ocr.cer20_v2_protocol import (
    ROOT,DIRECTORY,INITIAL,CONDITIONS,MODELS,SETTINGS,audit,read_csv,write_csv,write_json,sha,
)
from src.ocr.cer20_v2_runtime import (
    AugmentedTrainingDataset,WeakAugmentation,configure_model,recognize,should_select,
    set_partial_training_mode,optimizer_groups,frozen_encoder_digest,
)
from src.ocr.source_sampling import SourceQuotaBatchSampler


def saved_hashes(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in folder.iterdir() if p.is_file()}


def save_model(model,processor,folder):
    old_cache = model.decoder.config.use_cache
    model.decoder.config.use_cache = True
    model.save_pretrained(folder,safe_serialization=True)
    processor.save_pretrained(folder)
    model.decoder.config.use_cache = old_cache


def validate_completion(condition):
    folder = ROOT/'models'/MODELS[condition]
    completion = json.loads((folder/'completion.json').read_text(encoding='utf-8'))
    if completion['condition'] != condition or completion['protocol_sha256'] != sha(DIRECTORY/'protocol.json'):
        raise ValueError('Completion does not match current frozen protocol')
    if (not completion['encoder_gradients_observed'] or
            completion['frozen_encoder_initial_sha256'] != completion['frozen_encoder_final_sha256']):
        raise ValueError('Partial encoder training or frozen-feature preservation evidence failed')
    required = {'best/model.safetensors','best/config.json','final/model.safetensors',
                'experiment_config.json','training_loss.csv','validation_history.csv',
                'augmentation.csv','selection.json','best_validation_predictions.csv'}
    if not required.issubset(completion['artifacts']) or completion['update_attempts'] != SETTINGS['max_steps']:
        raise ValueError('Required completion evidence is missing')
    for relative,digest in completion['artifacts'].items():
        if sha(folder/relative) != digest:
            raise ValueError('Completed artifact changed: '+str(folder/relative))
    history = read_csv(folder/'validation_history.csv')
    training = read_csv(folder/'training_loss.csv')
    expected = list(range(0,SETTINGS['max_steps']+1,SETTINGS['validation_interval']))
    if [int(r['update_attempt']) for r in history] != expected:
        raise ValueError('Incomplete validation schedule')
    if [int(r['update_attempt']) for r in training] != list(range(1,SETTINGS['max_steps']+1)):
        raise ValueError('Incomplete training schedule')
    if any(int(r['historical_samples'])!=4 or int(r['glyph_samples'])!=12 for r in training):
        raise ValueError('Training source quota changed')
    actual = sum(1-int(r['optimizer_step_skipped']) for r in training)
    if actual != completion['actual_optimizer_steps']:
        raise ValueError('Actual update count mismatch')
    chosen = min(history,key=lambda r:(int(r['no_space_errors']),int(r['update_attempt'])))
    if (int(chosen['update_attempt']),int(chosen['no_space_errors'])) != (
            completion['selected_update_attempt'],completion['selected_validation_errors']):
        raise ValueError('Checkpoint was not selected by validation only')
    actual_at_attempt = {0:0}
    running = 0
    for row in training:
        skipped = int(row['optimizer_step_skipped'])
        if skipped not in (0,1):raise ValueError('Invalid AMP skip flag')
        running += 1-skipped
        if int(row['actual_optimizer_steps']) != running:
            raise ValueError('Cumulative optimizer update count is inconsistent')
        actual_at_attempt[int(row['update_attempt'])] = running
    if any(int(row['actual_optimizer_steps']) != actual_at_attempt[int(row['update_attempt'])] for row in history):
        raise ValueError('Validation update count is inconsistent')
    if completion['selected_actual_optimizer_steps'] != actual_at_attempt[completion['selected_update_attempt']]:
        raise ValueError('Selected optimizer update count is inconsistent')
    predictions = read_csv(folder/'best_validation_predictions.csv')
    if len(predictions)!=21 or sum(int(r['no_space_'+k]) for r in predictions for k in ['S','D','I']) != int(chosen['no_space_errors']):
        raise ValueError('Selected validation predictions disagree')
    return completion


def train(condition):
    protocol = audit()
    output = ROOT/'models'/MODELS[condition]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Output already exists; runner skips verified completed conditions only: '+str(output))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use this repository venv; no automatic CPU training fallback.')
    random.seed(SETTINGS['seed']);torch.manual_seed(SETTINGS['seed'])
    processor = TrOCRProcessor.from_pretrained(INITIAL,local_files_only=True)
    model = configure_model(VisionEncoderDecoderModel.from_pretrained(INITIAL,local_files_only=True).float().to('cuda'),processor)
    model.decoder.config.use_cache = False
    model.decoder.gradient_checkpointing_enable()
    groups = optimizer_groups(model)
    optimizer = torch.optim.AdamW(groups)
    frozen_before = frozen_encoder_digest(model)
    parameter_groups = [{'name':group['name'],'lr':group['lr'],
                         'parameters':sum(p.numel() for p in group['params'])} for group in groups]
    if parameter_groups[0]['parameters'] != 14172672:
        raise ValueError('Unexpected encoder parameter count')
    encoder_gradients_observed = False
    scaler = torch.amp.GradScaler('cuda')
    validation = read_csv(DIRECTORY/'validation.csv')
    output.mkdir(parents=True,exist_ok=True)
    configuration = {'condition':condition,'settings':SETTINGS,
                     'protocol_sha256':sha(DIRECTORY/'protocol.json'),
                     'train_manifest_sha256':sha(DIRECTORY/(condition+'.csv')),
                     'validation_manifest_sha256':sha(DIRECTORY/'validation.csv'),
                     'initial_model':INITIAL.relative_to(ROOT).as_posix(),
                     'initial_model_sha256':sha(INITIAL/'model.safetensors'),
                     'optimizer_parameter_groups':parameter_groups,
                     'trainable_encoder_names':[name for name,p in model.encoder.named_parameters() if p.requires_grad],
                     'frozen_encoder_initial_sha256':frozen_before,
                     'torch_version':torch.__version__,'cuda_version':torch.version.cuda,
                     'gpu':torch.cuda.get_device_name(0),
                     'inference':'FP32 weights with FP16 autocast; greedy; NFC; max_new_tokens 128; no LLM.',
                     'scope':protocol['scope']}
    write_json(output/'experiment_config.json',configuration)
    augmentation_fields = ['sample_position','image_path','rotate','angle','contrast','factor']
    with (output/'augmentation.csv').open('w',encoding='utf-8-sig',newline='') as augmentation_file, \
            (output/'training_loss.csv').open('w',encoding='utf-8-sig',newline='') as training_file, \
            (output/'validation_history.csv').open('w',encoding='utf-8-sig',newline='') as validation_file:
        aug_writer = csv.DictWriter(augmentation_file,fieldnames=augmentation_fields);aug_writer.writeheader()
        dataset = AugmentedTrainingDataset(DIRECTORY/(condition+'.csv'),processor,aug_writer)
        sampler = SourceQuotaBatchSampler(dataset.rows,1,16,1000,.25,4060)
        loader = DataLoader(dataset,batch_sampler=sampler,num_workers=0,
                            generator=torch.Generator().manual_seed(SETTINGS['seed']))
        iterator = iter(loader)
        training_fields = ['update_attempt','actual_optimizer_steps','mean_train_loss',
                           'optimizer_step_skipped','historical_samples','glyph_samples']
        train_writer = csv.DictWriter(training_file,fieldnames=training_fields);train_writer.writeheader()
        validation_fields = ['update_attempt','actual_optimizer_steps','strict_errors','strict_N','strict_CER',
                             'no_space_errors','no_space_N','no_space_CER','exact_match_regions','truncated_regions','selected']
        val_writer = csv.DictWriter(validation_file,fieldnames=validation_fields);val_writer.writeheader()
        best_errors = None;best_attempt = None;best_actual = None;actual_steps = 0

        def validate(attempt):
            nonlocal best_errors,best_attempt,best_actual
            predictions,summary = recognize(model,processor,validation,MODELS[condition])
            selected = should_select(summary['no_space_errors'],best_errors)
            if selected:
                save_model(model,processor,output/'best')
                write_csv(output/'best_validation_predictions.csv',predictions)
                best_errors = summary['no_space_errors'];best_attempt = attempt;best_actual = actual_steps
                write_json(output/'selection.json',{
                    'update_attempt':attempt,'actual_optimizer_steps':actual_steps,
                    'criterion':'validation_no_space_edit_count; earliest tie',
                    'validation_manifest_sha256':configuration['validation_manifest_sha256'],**summary})
            row = {'update_attempt':attempt,'actual_optimizer_steps':actual_steps,
                   **{k:summary[k] for k in validation_fields if k in summary},'selected':int(selected)}
            val_writer.writerow(row);validation_file.flush()
            print(f'[{condition}] validation {attempt}/1000 | no-space CER {summary["no_space_CER"]:.4%} | best at {best_attempt}',flush=True)

        set_partial_training_mode(model)
        validate(0)
        order_digest = hashlib.sha256()
        for attempt in range(1,SETTINGS['max_steps']+1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.;historical = 0
            for micro in range(SETTINGS['gradient_accumulation']):
                batch = next(iterator)
                historical += int(batch.pop('is_historical').sum().item())
                index = int(batch.pop('sample_index').item())
                order_digest.update(f'{attempt}:{micro}:{dataset.rows[index]["image_path"]}\n'.encode())
                batch = {k:v.to('cuda') for k,v in batch.items()}
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss; retain this incomplete run')
                loss_sum += loss.item()
                scaler.scale(loss/SETTINGS['gradient_accumulation']).backward()
            if historical != 4:raise RuntimeError('Observed historical quota must be 4/16')
            scaler.unscale_(optimizer)
            encoder_gradients_observed |= any(p.grad is not None for p in groups[0]['params'])
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            previous_scale = scaler.get_scale();scaler.step(optimizer);scaler.update()
            skipped = scaler.get_scale() < previous_scale
            actual_steps += int(not skipped)
            train_writer.writerow({'update_attempt':attempt,'actual_optimizer_steps':actual_steps,
                'mean_train_loss':loss_sum/16,'optimizer_step_skipped':int(skipped),
                'historical_samples':historical,'glyph_samples':16-historical})
            training_file.flush();augmentation_file.flush()
            if attempt==1 or attempt%10==0:
                print(f'[{condition}] train {attempt}/1000 | loss {loss_sum/16:.6f} | actual {actual_steps}',flush=True)
            if attempt%SETTINGS['validation_interval']==0:validate(attempt)
        save_model(model,processor,output/'final')
        if dataset.augmentation.count != 16000:raise ValueError('Augmentation presentation count mismatch')
        expected_augmentation = WeakAugmentation()
        for _ in range(16000):expected_augmentation.next_parameters()
        if dataset.augmentation.digest.hexdigest() != expected_augmentation.digest.hexdigest():
            raise ValueError('Augmentation recipe stream changed')
        planned_order = hashlib.sha256()
        for position,indices in enumerate(sampler):
            planned_order.update(f'{position//16+1}:{position%16}:{dataset.rows[indices[0]]["image_path"]}\n'.encode())
        if planned_order.hexdigest()!=order_digest.hexdigest():raise ValueError('Training order changed')
    frozen_after = frozen_encoder_digest(model)
    if frozen_after != frozen_before or not encoder_gradients_observed:
        raise ValueError('Frozen encoder changed or trainable encoder gradients were absent')
    artifacts = {}
    for relative in ['best','final']:
        artifacts.update({relative+'/'+name:digest for name,digest in saved_hashes(output/relative).items()})
    for name in ['training_loss.csv','validation_history.csv','augmentation.csv','selection.json',
                 'best_validation_predictions.csv','experiment_config.json']:
        artifacts[name] = sha(output/name)
    write_json(output/'completion.json',{
        'condition':condition,'protocol_sha256':configuration['protocol_sha256'],
        'update_attempts':1000,'actual_optimizer_steps':actual_steps,
        'selected_update_attempt':best_attempt,'selected_actual_optimizer_steps':best_actual,
        'selected_validation_errors':best_errors,'augmentation_count':16000,
        'augmentation_parameter_sha256':dataset.augmentation.digest.hexdigest(),
        'actual_order_sha256':order_digest.hexdigest(),'artifacts':artifacts,
        'encoder_gradients_observed':encoder_gradients_observed,
        'frozen_encoder_initial_sha256':frozen_before,'frozen_encoder_final_sha256':frozen_after,
    })
    validate_completion(condition)
    print(f'[{condition}] completed. Selected step {best_attempt}; final step 1000 saved separately.',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition',choices=CONDITIONS,required=True)
    args = parser.parse_args();train(args.condition)


if __name__ == '__main__':main()
