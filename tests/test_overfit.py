"""Test diagnostic artifacts with synthetic data, not a real detector training run."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import torch
from src import overfit

class TinyDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.roi_heads = torch.nn.Module()
        self.roi_heads.box_predictor = torch.nn.Module()
        self.roi_heads.box_predictor.cls_score = torch.nn.Linear(1, 1)
        with torch.no_grad(): self.roi_heads.box_predictor.cls_score.weight.fill_(1.)
    def forward(self, images, targets=None):
        w = self.roi_heads.box_predictor.cls_score.weight
        if self.training: return {'loss_classifier': w.square().sum()}
        return [{'boxes': torch.tensor([[1., 1., 10., 10.]] * 4),
                 'labels': torch.arange(1, 5), 'scores': torch.ones(4) * .9} for _ in images]

class FakeDataset:
    def __init__(self, *args):
        self.rows = [{'document_id': f'train:{i}', 'image_id': i} for i in range(12)]
        self.category_map = {i: i for i in range(1, 5)}
        self.anns = {i: [{'category_id': c} for c in range(1, 5)] for i in range(12)}
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        return torch.zeros(3, 16, 16), {'boxes': torch.tensor([[1., 1., 10., 10.]] * 4),
            'labels': torch.arange(1, 5), 'iscrowd': torch.zeros(4, dtype=torch.int64)}

def fake_reload(path, device, allow_smoke):
    assert allow_smoke
    state = torch.load(path, weights_only=True)
    model = TinyDetector(); model.load_state_dict(state['model'])
    return model.eval(), state

def fake_evaluate(model, dataset, device, output):
    # Exercise orchestration without claiming to validate COCO metric implementation.
    model.eval(); records = []
    for i in range(len(dataset)):
        image, target = dataset[i]
        pred = model([image])[0]
        records.append({'document_id': dataset.rows[i]['document_id'],
                        'target': {k: v.tolist() for k, v in target.items()},
                        'prediction': {k: v.tolist() for k, v in pred.items()}})
    output.mkdir(parents=True, exist_ok=True)
    metric = {'map_50_95': 0.0}
    for name, value in [('metrics', metric), ('errors', []), ('predictions', records)]:
        (output / (name + '.json')).write_text(json.dumps(value))
    return metric


class OverfitTests(unittest.TestCase):
    def test_selection_stable(self):
        ds = FakeDataset(); a = overfit.select_rows(ds, 8, 42); ds.rows.reverse()
        self.assertEqual(a, overfit.select_rows(ds, 8, 42))
        self.assertEqual(len({r['document_id'] for r in a}), 8)
    def test_parity_detects_changed_boxes(self):
        a = TinyDetector().eval()([torch.zeros(3, 16, 16)])
        b = [{k: v.clone() for k, v in a[0].items()}]; b[0]['boxes'][0, 0] += 1
        self.assertFalse(overfit.compare_predictions(a, b)['passed'])
    def test_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = root / 'manifest'; manifest.write_text('fixture'); out = root / 'run'
            argv = ['overfit', '--data-root', tmp, '--manifest', str(manifest), '--output', str(out),
                    '--images', '8', '--steps', '2', '--eval-every', '1', '--device', 'cpu', '--min-size', '32', '--max-size', '32']
            with patch.object(sys, 'argv', argv), patch.object(overfit, 'verify_approval', return_value={'annotation_sha256': {}}), patch.object(overfit, 'ReceiptDataset', FakeDataset), patch.object(overfit, 'build_model', side_effect=lambda *a, **k: TinyDetector()), patch.object(overfit, 'load_checkpoint', side_effect=fake_reload), patch.object(overfit, 'evaluate', side_effect=fake_evaluate):
                overfit.main()
            result = json.loads((out / 'diagnostic_summary.json').read_text())
            self.assertTrue(result['checkpoint_prediction_parity'])
            self.assertGreater(result['head_max_abs_update'], 0)
            self.assertTrue(result['all_logged_gradients_finite'])
            self.assertEqual(len(list((out / 'overlays').glob('*.jpg'))), 8)
            with zipfile.ZipFile(out / 'review_bundle.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertIn('run/diagnostic_summary.json', z.namelist())
                self.assertIn('run/overlays/00.jpg', z.namelist())
                self.assertFalse(any(n.endswith(('.pt', 'predictions.json')) for n in z.namelist()))
            with patch.object(sys, 'argv', argv), self.assertRaises(SystemExit): overfit.main()

if __name__ == '__main__': unittest.main()
