"""Controlled schedule, COCO metrics and interrupted-training tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from src import train, resume_check
from src.training import learning_rate
from src.evaluate import coco_metrics
from src.resume_check import close
from test_overfit import TinyDetector, FakeDataset

class SmallDataset(FakeDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(); self.rows = self.rows[:2]

class BaselineTests(unittest.TestCase):
    def test_schedule_boundaries(self):
        self.assertAlmostEqual(learning_rate(.0025, 0, 0), .0000025)
        self.assertAlmostEqual(learning_rate(.0025, 499, 1), .0025)
        self.assertAlmostEqual(learning_rate(.0025, 4000, 8), .00025)
        self.assertAlmostEqual(learning_rate(.0025, 5500, 11), .000025)

    def test_class_ap_perfect_missing_and_empty(self):
        record = {'target': {'boxes': [[1, 1, 10, 10]], 'labels': [1], 'iscrowd': [0]},
                  'prediction': {'boxes': [[1, 1, 10, 10]], 'labels': [1], 'scores': [.9]}}
        m = coco_metrics([record])
        self.assertAlmostEqual(m['per_class_ap']['SELLER']['ap_50_95'], 1.)
        self.assertIsNone(m['per_class_ap']['ADDRESS']['ap_50_95'])
        record['prediction'] = {'boxes': [], 'labels': [], 'scores': []}
        m = coco_metrics([record]); self.assertEqual(m['per_class_ap']['SELLER']['ap_50_95'], 0.)

    def test_resume_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = root/'manifest'; manifest.write_text('fixture')
            argv = ['check','--data-root',tmp,'--manifest',str(manifest),'--output',str(root/'probe'),'--device','cpu']
            with patch.object(sys,'argv',argv), patch.object(resume_check,'verify_approval'), \
                 patch.object(resume_check,'ReceiptDataset',SmallDataset), \
                 patch.object(resume_check,'build_model',side_effect=lambda *a, **k:TinyDetector()):
                resume_check.main()
            result = json.loads((root/'probe/resume_check.json').read_text())
            self.assertTrue(result['passed'])
            self.assertFalse((root/'probe/resume_probe.pt').exists())

    def test_epoch_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = root / 'manifest'; manifest.write_text('test')
            for split in ['train','val','test']: (root / (split+'.json')).write_text('{}')
            def run(out, extra):
                args = ['train','--data-root',tmp,'--manifest',str(manifest),'--output',str(out),
                        '--epochs','2','--batch-size','2','--device','cpu','--no-pretrained'] + extra
                with patch.object(sys,'argv',args), patch.object(train,'verify_approval'), \
                     patch.object(train,'ReceiptDataset',SmallDataset), \
                     patch.object(train,'build_model',side_effect=lambda *a, **k:TinyDetector()):
                    train.main()
            whole = root/'whole'; split = root/'split'
            run(whole,[]); run(split,['--stop-after-epoch','1'])
            run(split,['--resume',str(split/'last.pt')])
            a=torch.load(whole/'last.pt',weights_only=True); b=torch.load(split/'last.pt',weights_only=True)
            self.assertTrue(close(a['model'],b['model']))
            self.assertTrue(close(a['optimizer'],b['optimizer']))
            self.assertEqual(a['global_step'],b['global_step'])
            self.assertEqual([r['train_loss'] for r in a['history']], [r['train_loss'] for r in b['history']])
            self.assertEqual(len((split/'history.jsonl').read_text().splitlines()),2)
            self.assertTrue((split/'best.pt').is_file())

if __name__ == '__main__': unittest.main()
