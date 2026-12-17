"""Run a small reproduction without writing to any existing model or log."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys
import json
import math
import unittest
from libSSHMM import CompressedMatrix, CompressedVector, SuperStateHMM
from libAccuracy import Accuracy
from algo_SparseViterbi import disagg_algo as sparse, dict_argmax
from libPMF import EmpiricalPMF
from algo_Viterbi import disagg_algo as dense
from libDataLoaders import dataset_loader

SRC = Path(__file__).resolve().parent
DATA = 'AMPdsR1_1min_A'


class Checks(unittest.TestCase):
    def test_tie_order(self):
        scores = {7: 0.4, 1: 0.4, 4: 0.2}
        self.assertEqual(dict_argmax(scores), (0.4, 7))
        self.assertEqual(dict_argmax(scores, legacy_ties=True), (0.4, 1))
        scores.update({8: 0.1, 9: 0.1, 10: 0.5})
        self.assertEqual(dict_argmax(scores, legacy_ties=True), (0.5, 10))
        self.assertEqual(dict_argmax({}, legacy_ties=True), (0, 0))

    def test_negative_input(self):
        with self.assertRaises(ValueError):
            EmpiricalPMF('FRE', 50, [0, -1], verbose=False)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'AMPdsR1_example.csv'
            text = 'TimeStamp,WHE,FRE\n1,100,-10\n2,100,20\n'
            path.write_text(text)
            with self.assertRaisesRegex(ValueError, 'FRE at 1'):
                dataset_loader(str(path), ['FRE'], 0.1, verbose=False)
            data = dataset_loader(str(path), ['FRE'], 0.1, verbose=False, clip_negative=True)
            self.assertEqual(data.FRE.tolist(), [0, 2])
            self.assertEqual(data.UNE.tolist(), [10, 8])
            self.assertEqual(path.read_text(), text)

    def test_statistics(self):
        a = Accuracy(1, 1)
        for est, actual in [(1, 0), (0, 1)]:
            a.classification_result(0, [est], [actual], [2])
            a.measurement_result(0, [est], [actual])
        self.assertEqual(a.matthews_correl(0), -1)
        self.assertEqual(a.mape(0), 1)
        a = Accuracy(2, 1)
        self.assertTrue(math.isnan(a.mape()))
        a.measurement_result(0, [5, 5], [10, 10])
        a.measurement_result(0, [0, 1], [0, 0])
        self.assertEqual(a.mape(), 0.5)
        self.assertEqual(a.mape(0), 0.5)

    def test_unhashed_vector(self):
        v = CompressedVector('v', 10, 'none')
        v[3] = 7
        self.assertEqual(v[3], 7)
        # A very large logical dimension should not inflate a tiny sparse container.
        a = CompressedMatrix('A', 10**10, 3, 'hashing')
        a[1, 1] = 1
        self.assertLess(a.bytes(), 100000)
        self.assertGreater(a.bytes(), 0)

    def test_two_loads(self):
        with TemporaryDirectory() as directory:
            wd = Path(directory)
            for folder in ('models', 'logs', 'datasets'):
                (wd / folder).mkdir()
            data = Path('datasets') / (DATA + '.csv')
            shutil.copyfile(SRC / data, wd / data)

            def run(script, *args):
                return subprocess.check_output(
                    [sys.executable, '-B', str(SRC / script), *args],
                    cwd=wd, text=True)

            run('train_SSHMM.py', 'BigO_L02', DATA, '10', '200', 'noisy',
                '4', '1', 'BME,CDE')
            run('train_SSHMM.py', 'Batch_L02', DATA, '10', '200', 'noisy',
                '4', '1', 'BME,CDE', '--batch-build')
            self.assertEqual((wd/'models/Batch_L02.json').read_bytes(),
                             (wd/'models/BigO_L02.json').read_bytes())
            model = SuperStateHMM()
            model._fromdict(json.loads((wd/'models/BigO_L02.json').read_text())[0])
            self.assertEqual(model.K, 16)
            self.assertEqual([m.nonzero() for m in (model.P0, model.A, model.B)],
                             [13, 92, 2536])
            self.assertEqual([m.slots() for m in (model.P0, model.A, model.B)],
                             [13, 95, 2719])
            obs = dataset_loader(str(wd / data), model.labels, 10., False, False).WHE.to_list()
            for t in range(100):
                pair = obs[t:t+2]
                a, b = dense(model, pair), sparse(model, pair)
                self.assertEqual(a[:2], b[:2])
                self.assertEqual(a[2], [b[2].get(i, 0) for i in range(model.K)])
            for tag, algo, limit, expected in [
                ('sVa', 'SparseViterbi', '52000', (186027, 664957)),
                ('bVa', 'Viterbi', '8', (128, 2048))]:
                out = run('test_Algorithm.py', tag, 'BigO_L02', DATA, '10', 'A',
                          'noisy', limit, algo)
                lines = out.splitlines()
                i = next(j for j, line in enumerate(lines) if line.startswith('Test ID,Run Date,'))
                row = dict(zip(lines[i].split(','), lines[i+1].split(','), strict=True))
                self.assertEqual(row['Tests'], limit)
                self.assertEqual(tuple(int(row['Actual Calc Vp'+s]) for s in '12'), expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
