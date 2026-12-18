import argparse
import time
from pathlib import Path

import torch
import yaml

from .channel_flip import ChannelFlipAverage, fingerprint
from .config import validate
from .data import loaders
from .model import build_model
from .runtime import device_for, metadata, seed_all, synchronize, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--stage', type=int, choices=range(1, 5), required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--distill-weight', type=float, default=0.0)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.distill_weight < float('inf'):
        parser.error('distill weight must be finite and nonnegative')
    if args.epochs < 1 or not args.lr > 0:
        parser.error('epochs and lr must be positive')
    config = validate(yaml.safe_load(args.config.read_text(encoding='utf-8')))
    seed_all(config['seed'])
    device = device_for(args.device)
    train, _, indices = loaders(config)
    model = build_model()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()})
    wrapper = ChannelFlipAverage(model, args.stage).to(device)
    optimizer = torch.optim.Adam(wrapper.transform.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'train_indices.json', indices)
    info = metadata(config, device)
    info.update(stage=args.stage, epochs=args.epochs, lr=args.lr, optimizer='Adam',
                checkpoint=str(args.checkpoint.resolve()), base_sha256=fingerprint(args.checkpoint))
    info.update(distill_weight=args.distill_weight, temperature=1.0)
    history = []
    kl_history = []
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(args.epochs):
        total = 0.0
        total_kl = 0.0
        for images, _ in train:
            optimizer.zero_grad(set_to_none=True)
            mse, kl = wrapper.loss_terms(images.to(device), distill=args.distill_weight > 0)
            loss = mse + args.distill_weight * kl
            loss.backward()
            optimizer.step()
            total += mse.item() * len(images)
            total_kl += kl.item() * len(images)
        history.append(total / len(indices))
        kl_history.append(total_kl / len(indices))
        print(f'epoch={epoch + 1} mse={history[-1]:.7f} kl={kl_history[-1]:.7f}', flush=True)
    synchronize(device)
    info.update(seconds=time.perf_counter() - start, mse=history, kl=kl_history,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
    write_json(args.output / 'metadata.json', info)
    torch.save(dict(stage=args.stage, base_sha256=info['base_sha256'],
                    transform=wrapper.transform.state_dict()), args.output / 'transform.pt')


if __name__ == '__main__':
    main()
