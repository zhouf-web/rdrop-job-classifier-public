"""V7 ordinary cross-entropy full-parameter fine tuning and frozen evaluation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def verify_manifest(root, manifest, configured_base):
    root = Path(root).resolve(); configured_base = Path(configured_base).resolve()
    if Path(manifest.get('base_model', '')).resolve() != configured_base:
        raise ValueError('Configured base model differs from frozen manifest')
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root): raise ValueError('manifest path escapes root')
        if sha256(path) != expected: raise ValueError(f'Input hash mismatch: {name}')
    for name, expected in manifest['base_model_files'].items():
        path = Path(name).resolve()
        if not path.is_relative_to(configured_base): raise ValueError('Base file escapes configured model')
        if sha256(path) != expected: raise ValueError(f'Base model hash mismatch: {name}')


def select_model(baseline_accuracy, candidate_accuracy, baseline, candidate):
    return candidate if candidate_accuracy > baseline_accuracy else baseline


def training_schedule(train_rows, batch_size, accumulation_steps, epochs):
    values = (train_rows, batch_size, accumulation_steps, epochs)
    if any(value <= 0 for value in values):
        raise ValueError('训练行数、批大小、梯度累积步数和轮数必须为正数')
    steps_per_epoch = math.ceil(train_rows / (batch_size * accumulation_steps))
    total_steps = math.ceil(steps_per_epoch * epochs)
    interval = max(1, steps_per_epoch // 2)
    return steps_per_epoch, total_steps, interval


def training_text(row):
    return row['标题']


def metrics(labels, logits, n_classes=653, threshold=.6):
    import numpy as np
    from sklearn.metrics import f1_score
    labels = np.asarray(labels); logits = np.asarray(logits)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True)); probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = logits.argmax(axis=1); accepted = probabilities.max(axis=1) >= threshold
    return {
        'accuracy': float((predictions == labels).mean()),
        'macro_f1': float(f1_score(labels, predictions, labels=list(range(n_classes)), average='macro', zero_division=0)),
        'rejection_rate': float(1 - accepted.mean()),
        'accepted_accuracy': float((predictions[accepted] == labels[accepted]).mean()) if accepted.any() else 0.0,
        'accepted_count': int(accepted.sum()),
    }


def acquire_test_lock(run, selection):
    if selection['mode'] == 'smoke': raise ValueError('Cannot test smoke run')
    with (Path(run) / 'test_once.lock').open('x', encoding='utf-8') as stream:
        stream.write(datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['preflight', 'smoke', 'train', 'test'], required=True)
    parser.add_argument('--resume-run'); parser.add_argument('--run-dir')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    root = Path(config['output_root']).resolve(); base = Path(config['base_model']).resolve()
    manifest_path = root / 'manifest.json'; manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    required = {'data/train.csv', 'data/valid.csv', 'data/test.csv', 'data/label2id.json', 'data/id2label.json'}
    if not required.issubset(manifest['files']) or not manifest['base_model_files']:
        raise ValueError('Manifest does not freeze every required input')
    verify_manifest(root, manifest, base)
    mapping = json.loads((root / 'data/label2id.json').read_text(encoding='utf-8'))
    inverse = {int(k): v for k, v in json.loads((root / 'data/id2label.json').read_text(encoding='utf-8')).items()}
    if len(mapping) != 653 or set(mapping.values()) != set(range(653)) or any(inverse[value] != key for key, value in mapping.items()):
        raise ValueError('Exactly 653 mutually consistent labels required')

    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
    model_config = AutoConfig.from_pretrained(base, local_files_only=True)
    if model_config.num_labels != 653 or model_config.label2id != mapping or model_config.id2label != inverse:
        raise ValueError('V6 checkpoint label mappings differ')
    versions = {'python': sys.version, 'torch': torch.__version__, 'transformers': transformers.__version__,
                'platform': platform.platform(), 'cuda': torch.cuda.is_available(),
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if args.mode == 'preflight':
        print(json.dumps({'status': 'preflight_passed', 'labels': 653, 'versions': versions}, ensure_ascii=False)); return
    if args.mode in ('smoke', 'train') and not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    set_seed(config.get('seed', 42))
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)

    def dataset(split, limit=None):
        texts, labels = [], []
        with (root / 'data' / f'{split}.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                texts.append(training_text(row)); labels.append(mapping[row['职能小类']])
                if limit and len(texts) >= limit: break
        if not texts: raise ValueError(f'Empty {split}')
        data = Dataset.from_dict({'text': texts, 'labels': labels})
        return data.map(lambda batch: tokenizer(batch['text'], truncation=True, max_length=config.get('max_length', 64)), batched=True, remove_columns=['text'])

    def score(prediction):
        return metrics(prediction.label_ids, prediction.predictions, threshold=config.get('confidence_threshold', .6))

    def build_trainer(model_path, run, training=None, validation=None, smoke=False):
        model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        for parameter in model.parameters(): parameter.requires_grad_(True)
        train_rows = len(training) if training is not None else int(config['train_rows'])
        accumulation = config.get('gradient_accumulation_steps', 2); batch = config.get('batch_size', 16)
        steps_per_epoch, total_steps, interval = training_schedule(
            train_rows, batch, accumulation, config.get('epochs', 1))
        if smoke:
            total_steps, interval = 2, 1
        options = dict(
            output_dir=str(run / 'checkpoints'), learning_rate=config.get('learning_rate', 8e-6),
            num_train_epochs=config.get('epochs', 1), per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
            gradient_accumulation_steps=accumulation, weight_decay=config.get('weight_decay', .01),
            warmup_steps=max(1, int(total_steps * config.get('warmup_ratio', .1))), lr_scheduler_type='linear',
            seed=config.get('seed', 42), data_seed=config.get('seed', 42), report_to='none',
            eval_strategy='steps' if training is not None else 'no', save_strategy='steps' if training is not None else 'no',
            eval_steps=interval, save_steps=interval, load_best_model_at_end=training is not None,
            metric_for_best_model='accuracy', greater_is_better=True, save_total_limit=2,
            logging_steps=1 if smoke else 50, fp16=torch.cuda.is_available(), max_steps=2 if smoke else -1,
            optim='adamw_torch', dataloader_num_workers=0, dataloader_pin_memory=torch.cuda.is_available())
        return Trainer(model=model, args=TrainingArguments(**options), train_dataset=training, eval_dataset=validation,
                       processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=score)

    if args.mode == 'test':
        if not args.run_dir or args.resume_run: raise ValueError('test requires --run-dir only')
        run = Path(args.run_dir).resolve(); selection = json.loads((run / 'selection.json').read_text(encoding='utf-8'))
        if selection['manifest_sha256'] != sha256(manifest_path) or selection['config'] != config:
            raise ValueError('Frozen test inputs differ')
        selected_files = {str(path): sha256(path) for path in Path(selection['selected_model']).rglob('*') if path.is_file()}
        if selected_files != selection['selected_files']: raise ValueError('Selected model hash mismatch')
        acquire_test_lock(run, selection); test_data = dataset('test'); results = {}
        for name, model_path in [('baseline', str(base)), ('selected', selection['selected_model'])]:
            if name == 'selected' and str(model_path) == str(base): results[name] = results['baseline']; continue
            trainer = build_trainer(model_path, run); results[name] = trainer.evaluate(test_data, metric_key_prefix='test')
            del trainer
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        write_json(run / 'test_results.json', results); print(json.dumps(results, ensure_ascii=False)); return

    if args.run_dir: raise ValueError('--run-dir is only for test')
    smoke = args.mode == 'smoke'; resume = None
    if args.resume_run:
        run = Path(args.resume_run).resolve(); saved = json.loads((run / 'run.json').read_text(encoding='utf-8'))
        if saved['config'] != config or saved['mode'] != args.mode or saved['manifest_sha256'] != sha256(manifest_path):
            raise ValueError('Resume inputs differ')
        if (run / 'selection.json').exists(): raise ValueError('Completed run cannot resume')
        checkpoints = sorted((run / 'checkpoints').glob('checkpoint-*'), key=lambda path: int(path.name.split('-')[-1]))
        if not checkpoints: raise ValueError('No checkpoint to resume')
        resume = str(checkpoints[-1])
    else:
        run = root / 'runs' / f'{args.mode}_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}'
        run.mkdir(parents=True); write_json(run / 'run.json', {'config': config, 'mode': args.mode, 'manifest_sha256': sha256(manifest_path), 'versions': versions})
    write_json(run / 'status.json', {'status': 'running', 'resume_checkpoint': resume})
    try:
        train_data = dataset('train', 64 if smoke else None); valid_data = dataset('valid', 64 if smoke else None)
        trainer = build_trainer(base, run, train_data, valid_data, smoke)
        baseline_path = run / 'baseline_valid.json'
        baseline = json.loads(baseline_path.read_text(encoding='utf-8')) if baseline_path.exists() else trainer.evaluate(metric_key_prefix='eval')
        if not baseline_path.exists(): write_json(baseline_path, baseline)
        trainer.train(resume_from_checkpoint=resume)
        candidate = trainer.evaluate(metric_key_prefix='eval'); final_model = run / 'final_model'
        selected = select_model(baseline['eval_accuracy'], candidate['eval_accuracy'], str(base), str(final_model))
        if selected == str(final_model): trainer.save_model(final_model); tokenizer.save_pretrained(final_model)
        write_json(run / 'history.json', trainer.state.log_history)
        selected_files = {str(path): sha256(path) for path in Path(selected).rglob('*') if path.is_file()}
        write_json(run / 'selection.json', {'mode': args.mode, 'config': config, 'manifest_sha256': sha256(manifest_path),
                   'baseline_valid': baseline, 'candidate_valid': candidate, 'selected_model': selected,
                   'best_checkpoint': trainer.state.best_model_checkpoint, 'selected_files': selected_files})
        write_json(run / 'status.json', {'status': 'completed', 'selected_model': selected}); print(str(run))
    except BaseException as error:
        write_json(run / 'status.json', {'status': 'interrupted_or_failed', 'error': repr(error)}); raise


if __name__ == '__main__':
    main()
