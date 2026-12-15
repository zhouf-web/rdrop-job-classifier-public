import unittest
import pandas as pd
from v7_core import filter_supplement, normalize_title


def frame(rows):
    return pd.DataFrame(rows, columns=['链接', '标题', '职能小类'])


class V7DataRulesTest(unittest.TestCase):
    def setUp(self):
        self.old = frame([('old-url', 'old title', 'A'), ('other-url', 'other', 'B')])
        self.valid = frame([('v', 'valid title', 'A')])
        self.test = frame([('t', 'test title', 'B')])
        self.labels = {'A': 0, 'B': 1}

    def apply(self, rows):
        return filter_supplement(frame(rows), self.old, self.valid, self.test, self.labels)

    def test_normalization_only_for_comparison(self):
        self.assertEqual(normalize_title('\ufeffＡＢＣ  Job'), 'abc job')
        kept, _ = self.apply([('new-url', 'ＡＢＣ  Job', 'A')])
        self.assertEqual(kept.iloc[0]['标题'], 'ＡＢＣ  Job')

    def test_eval_overlap_removed(self):
        kept, rejected = self.apply([('x', ' VALID   TITLE ', 'B'), ('y', 'fresh', 'A')])
        self.assertEqual(kept['标题'].tolist(), ['fresh'])
        self.assertEqual(rejected.iloc[0]['排除原因'], 'evaluation_overlap')

    def test_unknown_empty_and_old_duplicate_or_conflict(self):
        kept, rejected = self.apply([
            ('1', '', 'A'), ('2', 'unknown', 'C'), ('3', 'OLD TITLE', 'A'),
            ('4', 'OTHER', 'A'), ('5', 'fresh', 'B')])
        self.assertEqual(kept['标题'].tolist(), ['fresh'])
        self.assertEqual(set(rejected['排除原因']), {
            'empty_title_or_label', 'unknown_label', 'already_in_train', 'old_label_conflict'})

    def test_internal_conflict_all_removed_and_duplicate_keeps_one(self):
        kept, rejected = self.apply([
            ('1', 'conflict', 'A'), ('2', 'CONFLICT', 'B'),
            ('3', 'same', 'A'), ('4', ' SAME ', 'A')])
        self.assertEqual(kept['标题'].tolist(), ['same'])
        self.assertEqual(set(rejected['排除原因']), {'new_label_conflict', 'duplicate_new'})

    def test_row_conservation(self):
        rows = [('1', 'fresh', 'A'), ('2', 'fresh', 'A'), ('3', 'test title', 'B')]
        kept, rejected = self.apply(rows)
        self.assertEqual(len(kept) + len(rejected), len(rows))

    def test_existing_split_overlap_fails_closed(self):
        with self.assertRaises(ValueError):
            filter_supplement(frame([('n', 'fresh', 'A')]), self.old, self.old, self.test, self.labels)


if __name__ == '__main__':
    unittest.main()
