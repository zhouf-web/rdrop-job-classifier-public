from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from v7_core import LABEL, NORMALIZED, REASON, TITLE, filter_supplement, normalize_frame, sha256_file, title_set, write_json


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser(description='准备 V7 最终补充训练数据')
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    root = Path(config['output_root'])
    source_path = Path(config['supplement_csv'])
    old_dir = Path(config['old_data_dir'])
    base_model = Path(config['base_model'])
    for name in ('sources', 'data', 'reports', 'runs'):
        (root / name).mkdir(parents=True, exist_ok=True)

    source = read_csv(source_path)
    if list(source.columns) != ['链接', TITLE, LABEL]:
        raise ValueError(f'25年源文件必须且只能有 链接、标题、职能小类；实际={list(source.columns)}')
    old = {name: read_csv(old_dir / f'{name}.csv') for name in ('train', 'valid', 'test')}
    label2id = json.loads((old_dir / 'label2id.json').read_text(encoding='utf-8'))
    id2label = json.loads((old_dir / 'id2label.json').read_text(encoding='utf-8'))
    if len(label2id) != 653 or set(label2id.values()) != set(range(653)):
        raise ValueError('V6 label2id 不是连续653类')
    kept, rejected = filter_supplement(source, old['train'], old['valid'], old['test'], label2id)

    old_train = normalize_frame(old['train'])[[TITLE, NORMALIZED, LABEL]].copy()
    if '数据来源' in old['train']:
        old_train['数据来源'] = old['train']['数据来源'].to_numpy()
    else:
        old_train['数据来源'] = 'v6_train'
    new_train = kept[[TITLE, NORMALIZED, LABEL]].copy(); new_train['数据来源'] = '25_supplement'
    train = pd.concat([old_train, new_train], ignore_index=True)
    valid = normalize_frame(old['valid'])[[TITLE, NORMALIZED, LABEL]]
    test = normalize_frame(old['test'])[[TITLE, NORMALIZED, LABEL]]
    train_titles, valid_titles, test_titles = map(title_set, (train, valid, test))
    if train_titles & valid_titles or train_titles & test_titles or valid_titles & test_titles:
        raise AssertionError('V7 最终数据存在评估泄漏')
    if set(train[LABEL]) != set(label2id) or not set(valid[LABEL]).issubset(label2id) or not set(test[LABEL]).issubset(label2id):
        raise AssertionError('V7 标签集合不符合冻结653类')

    train.to_csv(root / 'data/train.csv', index=False, encoding='utf-8-sig')
    # 评估集按字节复制，确保 V7 与 V6 的验证/测试口径完全相同。
    shutil.copy2(old_dir / 'valid.csv', root / 'data/valid.csv')
    shutil.copy2(old_dir / 'test.csv', root / 'data/test.csv')
    rejected.to_csv(root / 'reports/supplement_rejected.csv', index=False, encoding='utf-8-sig')
    write_json(root / 'data/label2id.json', label2id); write_json(root / 'data/id2label.json', id2label)
    shutil.copy2(source_path, root / 'sources' / source_path.name)

    audit = {
        'created_at': datetime.now().astimezone().isoformat(), 'source_rows': len(source),
        'supplement_kept_rows': len(kept), 'supplement_rejected_rows': len(rejected),
        'rejection_reasons': dict(sorted(Counter(rejected[REASON]).items())),
        'v6_train_rows': len(old_train), 'v7_train_rows': len(train),
        'valid_rows': len(valid), 'test_rows': len(test), 'label_count': len(label2id),
        'source_sha256': sha256_file(source_path),
        'source_snapshot_sha256': sha256_file(root / 'sources' / source_path.name),
    }
    if audit['source_rows'] != audit['supplement_kept_rows'] + audit['supplement_rejected_rows']:
        raise AssertionError('审计行数不守恒')
    write_json(root / 'reports/data_audit.json', audit)
    write_json(root / 'reports/class_counts.json', {
        'new': dict(sorted(new_train[LABEL].value_counts().to_dict().items())),
        'final': dict(sorted(train[LABEL].value_counts().to_dict().items()))})
    config['train_rows'] = len(train)
    write_json(args.config, config)
    relative_files = ['data/train.csv', 'data/valid.csv', 'data/test.csv', 'data/label2id.json',
                      'data/id2label.json', 'reports/class_counts.json']
    manifest = {
        'schema_version': 1, 'created_at': audit['created_at'], 'label_column': LABEL,
        'base_model': str(base_model.resolve()),
        'files': {name: sha256_file(root / name) for name in relative_files},
        'base_model_files': {str(path): sha256_file(path) for path in sorted(base_model.iterdir()) if path.is_file()},
        'source_snapshot': str((root / 'sources' / source_path.name).resolve()),
        'source_snapshot_sha256': audit['source_snapshot_sha256'],
    }
    write_json(root / 'manifest.json', manifest)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
