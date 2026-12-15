from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

TITLE = '标题'
NORMALIZED = '规范化标题'
LABEL = '职能小类'
REASON = '排除原因'


def normalize_title(value: object) -> str:
    if value is None or pd.isna(value):
        return ''
    text = unicodedata.normalize('NFKC', str(value).replace('\ufeff', ''))
    return re.sub(r'\s+', ' ', text).strip().casefold()


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if TITLE not in frame or LABEL not in frame:
        raise ValueError(f'数据必须包含 {TITLE} 和 {LABEL}')
    result = frame.copy()
    result[NORMALIZED] = result[TITLE].map(normalize_title)
    result[LABEL] = result[LABEL].fillna('').astype(str).str.strip()
    return result


def title_set(frame: pd.DataFrame) -> set[str]:
    return set(normalize_frame(frame)[NORMALIZED]) - {''}


def validate_splits(old_train, valid, test) -> None:
    train_titles, valid_titles, test_titles = map(title_set, (old_train, valid, test))
    if train_titles & valid_titles or train_titles & test_titles or valid_titles & test_titles:
        raise ValueError('冻结的 train/valid/test 存在规范化标题重叠')


def filter_supplement(new, old_train, valid, test, label2id):
    validate_splits(old_train, valid, test)
    data = normalize_frame(new).reset_index(drop=False).rename(columns={'index': '源行索引'})
    data[REASON] = ''
    invalid = data[NORMALIZED].eq('') | data[LABEL].eq('')
    data.loc[invalid, REASON] = 'empty_title_or_label'
    data.loc[data[REASON].eq('') & ~data[LABEL].isin(label2id), REASON] = 'unknown_label'

    active = data[data[REASON].eq('')]
    conflicts = set(active.groupby(NORMALIZED)[LABEL].nunique().loc[lambda x: x > 1].index)
    data.loc[data[REASON].eq('') & data[NORMALIZED].isin(conflicts), REASON] = 'new_label_conflict'

    eval_titles = title_set(valid) | title_set(test)
    data.loc[data[REASON].eq('') & data[NORMALIZED].isin(eval_titles), REASON] = 'evaluation_overlap'

    old = normalize_frame(old_train)[[NORMALIZED, LABEL]].drop_duplicates()
    old_map = old.drop_duplicates(NORMALIZED, keep=False).set_index(NORMALIZED)[LABEL]
    old_conflicting = set(old[old.duplicated(NORMALIZED, keep=False)][NORMALIZED])
    old_label = data[NORMALIZED].map(old_map)
    active = data[REASON].eq('')
    same = active & old_label.notna() & data[LABEL].eq(old_label)
    data.loc[same, REASON] = 'already_in_train'
    active = data[REASON].eq('')
    conflict = active & (old_label.notna() | data[NORMALIZED].isin(old_conflicting))
    data.loc[conflict, REASON] = 'old_label_conflict'

    active = data[REASON].eq('')
    duplicate = active & data.duplicated([NORMALIZED, LABEL], keep='first')
    data.loc[duplicate, REASON] = 'duplicate_new'
    kept = data[data[REASON].eq('')].drop(columns=REASON).copy()
    rejected = data[~data[REASON].eq('')].copy()
    if len(kept) + len(rejected) != len(new):
        raise AssertionError('新增数据行数不守恒')
    if kept[NORMALIZED].duplicated().any():
        raise AssertionError('保留数据仍有重复规范化标题')
    return kept, rejected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
