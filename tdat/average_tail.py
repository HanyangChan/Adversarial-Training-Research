"""Average the final training checkpoints and refresh BN on the fitting subset."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, update_bn

from .data import loaders
from .model import build_model
from .runtime import device_for, metadata, seed_all, synchronize, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    args = parser.parse_args()
    config = json.loads((args.run / 'metadata.json').read_text(encoding='utf-8'))['config']
    epochs = config['train']['epochs']
    if not 1 <= args.count <= epochs:
        parser.error('count must be within the training epoch range')
    device = device_for(args.device)
    seed_all(config['seed'])
    train, _, indices = loaders(config)
    if indices != json.loads((args.run / 'train_indices.json').read_text()):
        raise ValueError('Training subset differs from the recorded run')
    model = build_model()
    averaged = AveragedModel(model)
    start = time.perf_counter()
    for epoch in range(epochs - args.count, epochs):
        checkpoint = torch.load(args.run / f'epoch-{epoch:03d}.pt', map_location='cpu', weights_only=True)
        if checkpoint['epoch'] != epoch or checkpoint['metadata']['config'] != config:
            raise ValueError(f'Inconsistent checkpoint at epoch {epoch}')
        model.load_state_dict(checkpoint['model_state_dict'])
        averaged.update_parameters(model)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    update_bn(train, averaged.to(device), device=device)
    synchronize(device)
    info = metadata(config, device)
    info.update(source_run=str(args.run), averaged_epochs=list(range(epochs - args.count, epochs)),
                bn_examples=len(indices), seconds=time.perf_counter() - start,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(dict(model_state_dict=averaged.module.cpu().state_dict(), metadata=info), args.output / 'averaged.pt')
    write_json(args.output / 'averaging.json', info)


if __name__ == '__main__':
    main()
