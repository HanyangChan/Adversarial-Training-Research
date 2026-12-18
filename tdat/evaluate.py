import argparse
import functools
import time
from pathlib import Path
import torch
import yaml
from .config import validate
from .model import build_model
from .flip_average import FlipAverage
from .feature_flip import FeatureFlipAverage
from .filter_flip import FilterFlipAverage
from .channel_flip import ChannelFlipAverage, fingerprint
from .directional import add_predictions
from .data import loaders
from .attacks import accuracy, pgd
from .runtime import device_for, seed_all, metadata, write_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda','mps'])
    p.add_argument('--attack',choices=['clean','pgd20','autoattack'],required=True)
    flips = p.add_mutually_exclusive_group()
    flips.add_argument('--flip-average', action='store_true')
    flips.add_argument('--layer3-flip-average', action='store_true')
    flips.add_argument('--feature-flip-stage', type=int, choices=(1, 2, 3, 4))
    flips.add_argument('--channel-flip', type=Path)
    flips.add_argument('--filter-flip', action='store_true')
    p.add_argument('--output',required=True); args=p.parse_args()
    config=validate(yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))); seed_all(config['seed']); device=device_for(args.device)
    _,test,_=loaders(config); model=build_model().to(device)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    state=checkpoint.get('model_state_dict',checkpoint)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()}); model.eval()
    stage = 3 if args.layer3_flip_average else args.feature_flip_stage
    if args.filter_flip:
        stage = 3
        model = FilterFlipAverage(model).eval()
    elif args.channel_flip:
        saved = torch.load(args.channel_flip, map_location='cpu', weights_only=True)
        if saved['base_sha256'] != fingerprint(args.checkpoint):
            p.error('Channel transform and base checkpoint do not match')
        stage = saved['stage']
        # Keep the attack RNG independent of transform initialization.
        with torch.random.fork_rng(devices=[]):
            model = ChannelFlipAverage(model, stage).to(device).eval()
        model.transform.load_state_dict(saved['transform'])
    elif args.flip_average:
        model = FlipAverage(model).eval()
    elif stage:
        model = FeatureFlipAverage(model, stage).eval()
    start=time.perf_counter(); attack=None; e=config['eval']
    confusion = torch.zeros(10, 10, dtype=torch.long)
    if args.attack=='pgd20':
        attack=functools.partial(pgd,epsilon=e['epsilon']/255,alpha=e['alpha']/255,
                                steps=e['pgd_steps'],restarts=e['restarts'])
    if args.attack=='autoattack':
        from autoattack import AutoAttack
        # One call on the full test set preserves standard AutoAttack orchestration.
        pairs=list(test); x=torch.cat([b[0] for b in pairs]).to(device); y=torch.cat([b[1] for b in pairs]).to(device)
        adversary=AutoAttack(model,norm='Linf',eps=e['epsilon']/255,version=e['autoattack_version'],device=str(device),seed=config['seed'])
        adv=adversary.run_standard_evaluation(x,y,bs=config['train']['batch_size'])
        correct=0
        with torch.no_grad():
            for a,b in zip(adv.split(config['train']['batch_size']),y.split(config['train']['batch_size'])):
                predictions = model(a).argmax(1)
                correct+=predictions.eq(b).sum().item()
                add_predictions(confusion, b, predictions)
        result=correct/len(y)
    else: result=accuracy(model,test,device,attack,confusion=confusion)
    info=metadata(config,device); info.update(attack=args.attack,flip_average=args.flip_average,accuracy=result,examples=len(test.dataset),
        seconds=time.perf_counter()-start,checkpoint=str(Path(args.checkpoint).resolve()))
    info.update(layer3_flip_average=stage == 3 and not args.channel_flip and not args.filter_flip,
                filter_matches=model.matches.tolist() if args.filter_flip else None,
                channel_flip=str(args.channel_flip.resolve()) if args.channel_flip else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                feature_flip_stage=stage, test_index_range=[0, len(test.dataset)-1])
    rates = [(row.double() / row.sum()).tolist() if row.sum() else [None] * len(row)
             for row in confusion]
    info.update(confusion_counts=confusion.tolist(), prediction_rates=rates,
                class_accuracy=[row[i] for i, row in enumerate(rates)])
    write_json(Path(args.output),info)
    print(f"{args.attack} accuracy={result:.4f} examples={len(test.dataset)} seconds={info['seconds']:.2f}")

if __name__=='__main__': main()
