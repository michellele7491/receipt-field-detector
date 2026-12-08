"""Compare one uninterrupted update with the same update after checkpoint restore."""
import argparse
import gc
import json
import random
from pathlib import Path
import numpy as np
import torch
from .data import ReceiptDataset, sha256, verify_approval
from .model import build_model
from .training import learning_rate, optimizer_step, rng_state, restore_training


def cpu_copy(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_copy(v) for v in value]
    return value


def close(a, b):
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and bool(torch.allclose(a, b, atol=1e-6, rtol=1e-5))
    if isinstance(a, dict): return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True); p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True); p.add_argument('--device', default='cuda')
    a = p.parse_args(); out = Path(a.output)
    if out.exists() and any(out.iterdir()): p.error('Choose a new run name')
    verify_approval(a.manifest, a.data_root)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    ds = ReceiptDataset(a.data_root, a.manifest, 'train', limit=2)
    batch = [ds[i] for i in range(2)]
    images = [x.to(a.device) for x, _ in batch]
    targets = [{k: v.to(a.device) for k, v in t.items()} for _, t in batch]
    model = build_model(pretrained=True).to(a.device)
    def optimizer(m):
        return torch.optim.SGD([v for v in m.parameters() if v.requires_grad], lr=.0025, momentum=.9, weight_decay=.0005)
    opt = optimizer(model)
    optimizer_step(model, opt, images, targets, learning_rate(.0025, 0, 0))
    state = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'rng': rng_state(),
             'trainable_parameters': [n for n, v in model.named_parameters() if v.requires_grad],
             'global_step': 1}
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'resume_probe.pt'; torch.save(state, checkpoint); del state
    next_lr = learning_rate(.0025, 1, 0)
    expected_loss = optimizer_step(model, opt, images, targets, next_lr)[0]
    expected_model, expected_opt = cpu_copy(model.state_dict()), cpu_copy(opt.state_dict())
    del model, opt; gc.collect()
    if a.device.startswith('cuda'): torch.cuda.empty_cache()
    model = build_model(pretrained=False).to(a.device); opt = optimizer(model)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restore_training(model, opt, state, a.device)
    restored_lr = learning_rate(.0025, state['global_step'], 0)
    del state
    actual_loss = optimizer_step(model, opt, images, targets, restored_lr)[0]
    result = {'model_matches': close(expected_model, cpu_copy(model.state_dict())),
              'optimizer_matches': close(expected_opt, cpu_copy(opt.state_dict())),
              'loss_matches': bool(np.isclose(expected_loss, actual_loss, atol=1e-6, rtol=1e-5)),
              'lr_matches': next_lr == restored_lr, 'expected_loss': expected_loss, 'actual_loss': actual_loss,
              'atol': 1e-6, 'rtol': 1e-5, 'scope': 'same next batch after restore; not a full training benchmark',
              'manifest_sha256': sha256(a.manifest),
              'code_sha256': {f.name: sha256(f) for f in Path(__file__).parent.glob('*.py')}}
    result['passed'] = all(result[k] for k in ('model_matches', 'optimizer_matches', 'loss_matches', 'lr_matches'))
    (out / 'resume_check.json').write_text(json.dumps(result, indent=2))
    checkpoint.unlink()  # Temporary probe is not a product or resumable baseline checkpoint.
    print(json.dumps(result, indent=2), flush=True)
    if not result['passed']: raise RuntimeError('Resume check failed; do not start baseline')


if __name__ == '__main__': main()
