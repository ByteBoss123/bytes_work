import unittest

import numpy as np

from pbm.notes_hybrid import combine, cross_fit


class HybridTests(unittest.TestCase):
    def test_rules(self):
        a, b = [(0, 3, 'DRUG')], [(1, 4, 'DRUG'), (6, 9, 'DRUG')]
        self.assertEqual(combine(a, b, 'DRUG', 'both agree'), set())
        self.assertEqual(combine(a, b, 'DRUG', 'lexicon + non-overlapping llm'), {(0, 3, 'DRUG'), (6, 9, 'DRUG')})

    def test_picks_the_better_source_without_seeing_the_held_out_note(self):
        rows = [{'text': 'x' * 10, 'spans': [(0, 3, 'DRUG'), (5, 7, 'ROUTE')]} for _ in range(10)]
        lex, llm = [[(0, 3, 'DRUG')]] * 10, [[(5, 7, 'ROUTE')]] * 10
        pred, chosen = cross_fit(rows, lex, llm, np.arange(10))
        self.assertTrue(all(set(p) == set(r['spans']) for p, r in zip(pred, rows)))
        self.assertEqual(len(chosen), 5)


if __name__ == '__main__':
    unittest.main()
