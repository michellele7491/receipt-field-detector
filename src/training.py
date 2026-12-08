"""Shared baseline schedule, optimizer step and restart state."""
import random
import numpy as np
import torch


def learning_rate(base, completed_steps, epoch, warmup_steps=500, milestones=(8, 11)):
    # First update uses 0.001*base; update 500 reaches base for a 500-step warm-up.
    fraction = min(completed_steps / max(warmup_steps - 1, 1), 1.) if warmup_steps else 1.
    warmup = .001 + .999 * fraction
    return base * warmup * .1 ** sum(epoch >= m for m in milestones)


def rng_state():
    n = np.random.get_state()
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'numpy': [n[0], n[1].tolist(), n[2], n[3], n[4]],
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    n = state['numpy']; np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def restore_training(model, optimizer, checkpoint, device):
    names = [n for n, v in model.named_parameters() if v.requires_grad]
    if names != checkpoint['trainable_parameters']:
        raise ValueError('Trainable parameter groups changed')
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor): state[key] = value.to(device)
    restore_rng(checkpoint['rng'])


def optimizer_step(model, optimizer, images, targets, lr, clip=1.):
    model.train()
    for group in optimizer.param_groups: group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    losses = model(images, targets); total = sum(losses.values())
    if not torch.isfinite(total): raise RuntimeError('Non-finite training loss')
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()
    return float(total.detach()), {k: float(v.detach()) for k, v in losses.items()}, float(norm)
