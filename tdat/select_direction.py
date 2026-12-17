"""Select and confirm one directed confusion on unused official training samples."""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .attacks import accuracy, pgd
from .config import validate
from .directional import error_rates, select_pair
from .model import build_model
from .runtime import device_for, metadata, seed_all, write_json


def split_unused(targets, fitted, per_class, seed):
    if per_class < 1:
        raise ValueError('per-class must be positive')
    available = np.ones(len(targets), dtype=bool)
    indices = np.asarray(fitted)
    if indices.ndim != 1 or indices.dtype.kind not in 'iu' or (
        (indices < 0).any() or (indices >= len(targets)).any() or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError('Invalid baseline training indices')
    available[indices] = False
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    discovery, confirmation = [], []
    for label in range(10):
        pool = rng.permutation(np.flatnonzero(available & (targets == label)))
        if len(pool) < 2 * per_class:
            raise ValueError('Insufficient unused training samples. Use a reduced baseline.')
        discovery.extend(pool[:per_class].tolist())
        confirmation.extend(pool[per_class:2 * per_class].tolist())
    return discovery, confirmation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--per-class', type=int, default=200)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = validate(checkpoint['metadata']['config'])
    if (checkpoint['epoch'] != config['train']['epochs'] - 1 or config['feature_consistency']['enabled']
            or config.get('directional_margin', {}).get('enabled')
            or config.get('training_entrypoint', 'tdat.train') != 'tdat.train'):
        parser.error('Supply the final checkpoint of the reference TDAT run')
    fitted = json.loads((args.checkpoint.parent / 'train_indices.json').read_text())
    data = datasets.CIFAR10(config['data']['root'], train=True, transform=transforms.ToTensor())
    splits = split_unused(data.targets, fitted, args.per_class, config['seed'])
    device = device_for(args.device)
    seed_all(config['seed'])
    model = build_model().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    e = config['eval']
    attack = functools.partial(pgd, steps=e['pgd_steps'], restarts=e['restarts'],
                               alpha=e['alpha']/255, epsilon=e['epsilon']/255)
    args.output.mkdir(parents=True, exist_ok=False)
    report = metadata(config, device)
    report['checkpoint'] = str(args.checkpoint.resolve())
    pair = None
    for name, indices in zip(('discovery', 'confirmation'), splits):
        matrix = torch.zeros(10, 10, dtype=torch.long)
        loader = DataLoader(Subset(data, indices), batch_size=config['train']['batch_size'])
        accuracy(model, loader, device, attack, confusion=matrix)
        if name == 'discovery':
            pair = select_pair(matrix)
        rates = error_rates(matrix)
        gap = float(rates[pair] - rates[pair[::-1]]) if pair else 0.
        report[name] = dict(indices=indices, counts=matrix.tolist(), gap=gap)
    report.update(pair=pair, confirmed=pair is not None and gap > 0)
    write_json(args.output / 'selection.json', report)
    if report['confirmed']:
        for name, (source, rival) in [('forward', pair), ('reverse', pair[::-1])]:
            settings = dict(enabled=True, source=source, rival=rival, weight=1., margin=1.)
            output = dict(config, directional_margin=settings)
            (args.output / f'{name}.yaml').write_text(
                yaml.safe_dump(output, allow_unicode=True, sort_keys=False), encoding='utf-8')
    print('confirmed:', report['confirmed'], 'pair:', pair, 'confirmation gap:', gap)


if __name__ == '__main__':
    main()
