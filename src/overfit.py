"""Diagnostic learning test on a fixed training subset, never a benchmark model."""
import argparse
import gc
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import ReceiptDataset, LABELS, sha256, verify_approval
from .model import build_model, load_checkpoint
from .evaluate import evaluate
from .bundle_results import bundle


def select_rows(dataset, count, seed):
    """Seeded greedy coverage followed by random fill; independent of manifest order."""
    candidates = sorted(dataset.rows, key=lambda r: r['document_id'])
    random.Random(seed).shuffle(candidates)
    chosen, covered = [], set()
    for row in candidates:
        labels = {dataset.category_map[a['category_id']] for a in dataset.anns[row['image_id']]}
        if labels - covered:
            chosen.append(row)
            covered |= labels
        if covered == set(LABELS):
            break
    if covered != set(LABELS) or len(chosen) > count:
        raise ValueError('Cannot cover all four classes with this subset')
    ids = {r['document_id'] for r in chosen}
    chosen += [r for r in candidates if r['document_id'] not in ids][:count - len(chosen)]
    if len(chosen) != count:
        raise ValueError('Not enough training images')
    return chosen


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def compare_predictions(expected, actual, atol=1e-4, rtol=1e-4):
    checks = []
    for a, b in zip(expected, actual):
        same_shapes = all(a[k].shape == b[k].shape for k in ('boxes', 'scores', 'labels'))
        passed = same_shapes and torch.equal(a['labels'], b['labels']) and all(
            torch.allclose(a[k], b[k], atol=atol, rtol=rtol) for k in ('boxes', 'scores'))
        checks.append(bool(passed))
    return {'passed': len(expected) == len(actual) and all(checks),
            'images': len(expected), 'per_image': checks, 'atol': atol, 'rtol': rtol}


def figures(out, dataset, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    history = [json.loads(x) for x in (out / 'history.jsonl').read_text().splitlines()]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([x['step'] for x in history], [x['train_loss'] for x in history], alpha=.35, label='Batch loss')
    if len(history) >= 20:
        smooth = np.convolve([x['train_loss'] for x in history], np.ones(20)/20, mode='valid')
        ax.plot([x['step'] for x in history][19:], smooth, label='20-step mean')
    ax.set(xlabel='Optimizer step', ylabel='Loss', title='Training-subset diagnostic')
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'loss_curve.png', dpi=130); plt.close(fig)
    overlays = out / 'overlays'; overlays.mkdir(exist_ok=True)
    # All subset images, with identical coordinates and confidence threshold.
    for i, record in enumerate(records):
        image, target = dataset[i]
        fig, axes = plt.subplots(1, 2, figsize=(10, 7))
        for ax, title in zip(axes, ['Ground truth', 'Prediction (score >= 0.5)']):
            ax.imshow(image.permute(1, 2, 0).numpy()); ax.axis('off'); ax.set_title(title)
        for box, label in zip(target['boxes'].tolist(), target['labels'].tolist()):
            x, y, x2, y2 = box
            axes[0].add_patch(patches.Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor='lime', linewidth=1))
            axes[0].text(x, y, LABELS[label], fontsize=6, color='black', backgroundcolor='white')
        pred = record['prediction']
        for box, label, score in zip(pred['boxes'], pred['labels'], pred['scores']):
            if score < .5: continue
            x, y, x2, y2 = box
            axes[1].add_patch(patches.Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor='red', linewidth=1))
            axes[1].text(x, y, f'{LABELS[label]} {score:.2f}', fontsize=6, color='black', backgroundcolor='white')
        fig.suptitle(record['document_id']); fig.tight_layout()
        fig.savefig(overlays / f'{i:02d}.jpg', dpi=100); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--images', type=int, default=12)
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--lr', type=float, default=.0025)
    p.add_argument('--warmup-steps', type=int, default=20)
    p.add_argument('--min-size', type=int, default=640)
    p.add_argument('--max-size', type=int, default=1024)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if not (8 <= a.images <= 16 and a.steps >= 1 and 1 <= a.batch_size <= a.images
            and a.eval_every >= 1 and a.warmup_steps >= 0 and a.lr > 0
            and 32 <= a.min_size <= a.max_size):
        p.error('Invalid diagnostic budget or dimensions')
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        p.error('Use a new diagnostic run name; existing evidence is not overwritten')
    approval = verify_approval(a.manifest, a.data_root)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dataset = ReceiptDataset(a.data_root, a.manifest, 'train')
    dataset.rows = select_rows(dataset, a.images, a.seed)
    # Cache only this small subset in host RAM; no validation/test examples enter training.
    cached = [dataset[i] for i in range(len(dataset))]
    counts = {name: 0 for name in LABELS.values()}
    for image, target in cached:
        assert image.dtype == torch.float32 and image.ndim == 3 and image.shape[0] == 3
        assert 0 <= float(image.min()) <= float(image.max()) <= 1
        assert target['labels'].dtype == torch.int64
        assert set(target['labels'].tolist()) <= set(LABELS)
        for label in target['labels'].tolist(): counts[LABELS[label]] += 1
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a).copy(); cfg.update(diagnostic='overfit_train_subset', augmentation=False)
    atomic_json(out / 'config.json', cfg)
    atomic_json(out / 'subset.json', {'split': 'train', 'seed': a.seed, 'class_boxes': counts,
                                   'document_ids': [r['document_id'] for r in dataset.rows]})
    session = out / 'sessions' / str(time.time_ns()); (session / 'source').mkdir(parents=True)
    for f in Path(__file__).parent.glob('*.py'): shutil.copy2(f, session / 'source' / f.name)
    (out / 'environment.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    atomic_json(out / 'provenance.json', {
        'manifest_sha256': sha256(a.manifest), 'annotation_sha256': approval['annotation_sha256'],
        'torch': str(torch.__version__), 'device': a.device,
        'gpu': torch.cuda.get_device_name(0) if a.device.startswith('cuda') else None,
        'code_sha256': {f.name: sha256(f) for f in Path(__file__).parent.glob('*.py')}})
    print('Subset:', json.dumps(counts), flush=True)
    model = build_model(a.min_size, a.max_size, pretrained=True).to(a.device)
    trainable = [n for n, v in model.named_parameters() if v.requires_grad]
    atomic_json(out / 'trainable_parameters.json', trainable)
    optimizer = torch.optim.SGD([v for v in model.parameters() if v.requires_grad],
                                lr=a.lr, momentum=.9, weight_decay=.0005)
    initial_head = model.roi_heads.box_predictor.cls_score.weight.detach().cpu().clone()
    before = evaluate(model, dataset, a.device, out / 'subset_step_0000')
    print('Initial subset AP:', before['map_50_95'], flush=True)
    rng = random.Random(a.seed); order = []
    final = None
    for step in range(1, a.steps + 1):
        started = time.perf_counter()
        if len(order) < a.batch_size:
            new = list(range(len(dataset))); rng.shuffle(new); order.extend(new)
        indices, order = order[:a.batch_size], order[a.batch_size:]
        images = [cached[i][0].to(a.device) for i in indices]
        targets = [{k: v.to(a.device) for k, v in cached[i][1].items()} for i in indices]
        lr = a.lr * min(1., step / max(1, a.warmup_steps))
        for group in optimizer.param_groups: group['lr'] = lr
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses = model(images, targets); loss = sum(losses.values())
        if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss at step {step}')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        row = {'step': step, 'train_loss': float(loss.detach()),
               'loss_components': {k: float(v.detach()) for k, v in losses.items()},
               'grad_norm_before_clip': float(norm), 'lr': lr,
               'step_seconds': time.perf_counter() - started}
        with (out / 'history.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
        if step == 1 or step % 10 == 0: print(json.dumps(row), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            final = evaluate(model, dataset, a.device, out / f'subset_step_{step:04}')
            checkpoint = {'schema_version': 1, 'smoke': True, 'diagnostic': 'overfit_train_subset',
                          'model': model.state_dict(), 'config': cfg, 'step': step,
                          'trainable_parameters': trainable, 'optimizer': optimizer.state_dict(),
                          'manifest_sha256': sha256(a.manifest)}
            torch.save(checkpoint, out / 'diagnostic.tmp')
            (out / 'diagnostic.tmp').replace(out / 'diagnostic.pt')
            del checkpoint
            bundle(out, out / 'review_bundle.zip')
            print(f'Step {step}: subset AP={final["map_50_95"]:.4f}; checkpoint saved', flush=True)
    head_delta = float((model.roi_heads.box_predictor.cls_score.weight.detach().cpu() - initial_head).abs().max())
    model.eval()
    with torch.inference_mode():
        expected = [{k: v.cpu() for k, v in model([cached[i][0].to(a.device)])[0].items()}
                    for i in range(len(dataset))]
    # Free the training model before constructing the reload model on a modest GPU.
    del optimizer, model, loss, losses, images, targets
    gc.collect()
    if a.device.startswith('cuda'): torch.cuda.empty_cache()
    reloaded, checkpoint = load_checkpoint(out / 'diagnostic.pt', a.device, allow_smoke=True)
    del checkpoint
    with torch.inference_mode():
        actual = [{k: v.cpu() for k, v in reloaded([cached[i][0].to(a.device)])[0].items()}
                  for i in range(len(dataset))]
    parity = compare_predictions(expected, actual)
    atomic_json(out / 'checkpoint_check.json', parity)
    history = [json.loads(line) for line in (out / 'history.jsonl').read_text().splitlines()]
    window = min(20, len(history))
    summary = {'diagnostic_only': True, 'steps_completed': a.steps, 'images': len(dataset),
               'loss_first_window': float(np.mean([h['train_loss'] for h in history[:window]])),
               'loss_last_window': float(np.mean([h['train_loss'] for h in history[-window:]])),
               'window_steps': window, 'initial_subset_ap': before['map_50_95'],
               'final_subset_ap': final['map_50_95'], 'head_max_abs_update': head_delta,
               'all_logged_gradients_finite': all(np.isfinite(h['grad_norm_before_clip']) for h in history),
               'checkpoint_prediction_parity': parity['passed'],
               'interpretation': 'Training subset only. Review loss, AP and overlays together; no generalization claim. Reload parity is not optimizer resume verification.'}
    atomic_json(out / 'diagnostic_summary.json', summary)
    records = json.loads((out / f'subset_step_{a.steps:04}' / 'predictions.json').read_text())
    figures(out, dataset, records)
    bundle(out, out / 'review_bundle.zip')
    print(json.dumps(summary, indent=2), flush=True)
    if not parity['passed'] or head_delta == 0:
        raise RuntimeError('Checkpoint parity or parameter update check failed; inspect summary')


if __name__ == '__main__': main()
