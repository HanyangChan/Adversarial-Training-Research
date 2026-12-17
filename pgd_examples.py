"""Run from the TDAT project root. Find and visualize two successful PGD-10 attacks."""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor

sys.path.insert(0, str(Path.cwd()))
from tdat.attacks import pgd
from tdat.model import build_model


def select_examples(model, dataset, device):
    # Search in fixed order, keeping only clean-correct -> adversarial-wrong cases.
    chosen, originals, adversarials, clean_probs, attack_probs = [], [], [], [], []
    stats = dict(clean_screened=0, attacked=0, successful_in_attacked_batches=0)
    for start in range(0, len(dataset), 32):
        pairs = [dataset[i] for i in range(start, min(start + 32, len(dataset)))]
        x = torch.stack([p[0] for p in pairs]).to(device)
        y = torch.tensor([p[1] for p in pairs], device=device)
        with torch.no_grad():
            clean = model(x).softmax(1)
            correct = clean.argmax(1).eq(y).nonzero().flatten()
        stats['clean_screened'] += len(pairs)
        if not len(correct):
            continue
        cx, cy = x[correct], y[correct]
        adv = pgd(model, cx, cy, epsilon=8/255, alpha=2/255, steps=10, restarts=1)
        assert (adv-cx).abs().max().item() <= 8/255 + 1e-6
        assert adv.min() >= 0 and adv.max() <= 1
        with torch.no_grad():
            attacked = model(adv).softmax(1)
            successes = attacked.argmax(1).ne(cy).nonzero().flatten().tolist()
        stats['attacked'] += len(correct)
        stats['successful_in_attacked_batches'] += len(successes)
        for j in successes:
            i = correct[j].item()
            chosen.append((start + i, pairs[i][0], pairs[i][1]))
            originals.append(cx[j].detach())
            adversarials.append(adv[j].detach())
            clean_probs.append(clean[i].detach())
            attack_probs.append(attacked[j].detach())
            if len(chosen) == 2:
                break
        print(f"Screened {stats['clean_screened']}/{len(dataset)}, "
              f"attacked {stats['attacked']}, selected {len(chosen)}/2", flush=True)
        if len(chosen) == 2:
            break
    stats['selected'] = len(chosen)
    stats['status'] = 'complete' if len(chosen) == 2 else 'insufficient_successes'
    if not chosen:
        return chosen, None, None, None, None, stats
    return (chosen, torch.stack(originals), torch.stack(adversarials),
            torch.stack(clean_probs), torch.stack(attack_probs), stats)


def render(x, adv, records, target):
    canvas = Image.new('RGB', (1020, 60 + 350 * len(records)), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), 'PGD-10 | Linf <= 8/255 | Successful attacks only (clean correct -> attacked wrong)', fill='black')
    for row, r in enumerate(records):
        top = 48 + row * 350
        draw.text((16, top), f"Test #{r['index']} | True: {r['true_label']} | Changed: {r['changed']}", fill='black')
        # Neutral gray = zero perturbation; scaled only for noise visualization.
        noise = ((adv[row] - x[row]) / (2 * (8 / 255)) + 0.5).clamp(0, 1)
        panels = [x[row], adv[row], noise]
        labels = [f"Clean: {r['clean_prediction']} ({r['clean_confidence']:.1%})",
                  f"PGD-10: {r['adversarial_prediction']} ({r['adversarial_confidence']:.1%})",
                  'Noise (amplified; gray = zero)']
        for col, (tensor, label) in enumerate(zip(panels, labels)):
            left = 16 + col * 338
            draw.text((left, top + 24), label, fill='black')
            pixels = tensor.detach().cpu().permute(1, 2, 0).mul(255).round().byte().numpy()
            panel = Image.fromarray(pixels).resize((288, 288), Image.Resampling.NEAREST)
            canvas.paste(panel, (left, top + 46))
    canvas.save(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default='runs/baseline-s0/epoch-109.pt')
    p.add_argument('--data', default='data')
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--output', default='runs/pgd10-success-examples')
    args = p.parse_args()
    out = Path(args.output)
    if out.exists():
        p.error(f'Output already exists: {out}. Choose a new --output directory.')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = build_model().to(device)
    state = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()})
    model.eval()
    dataset = CIFAR10(args.data, train=False, download=False, transform=ToTensor())
    selected, x, adv, clean, attacked, search = select_examples(model, dataset, device)
    records = []
    for i, (index, _, label) in enumerate(selected):
        before, after = clean[i].argmax().item(), attacked[i].argmax().item()
        record = dict(index=index, true_label=dataset.classes[label],
                      clean_prediction=dataset.classes[before], clean_confidence=clean[i, before].item(),
                      adversarial_prediction=dataset.classes[after], adversarial_confidence=attacked[i, after].item(),
                      true_class_probability_before=clean[i, label].item(),
                      true_class_probability_after=attacked[i, label].item(),
                      changed=before != after, max_pixel_change=(adv[i]-x[i]).abs().max().item())
        records.append(record)
        print(f"#{index} True={record['true_label']}: "
              f"{record['clean_prediction']} ({record['clean_confidence']:.1%}) -> "
              f"{record['adversarial_prediction']} ({record['adversarial_confidence']:.1%}), changed={record['changed']}")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(checkpoint=str(Path(args.checkpoint).resolve()), seed=0,
                  selection='First two successful attacks in dataset order, conditioned on clean correctness',
                  search=search,
                  attack=dict(name='PGD-10', epsilon=8/255, alpha=2/255, restarts=1,
                              note='Same upstream early-stop implementation as epoch evaluation; up to 10 updates'),
                  note='Only attack successes are shown; this selection cannot estimate robustness accuracy. Predictions use float tensors; PNG is for display.',
                  examples=records)
    (out/'predictions.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if selected:
        torch.save(dict(clean=x.cpu(), adversarial=adv.cpu(), labels=torch.tensor([s[2] for s in selected]),
                        indices=[s[0] for s in selected]), out/'examples.pt')
        render(x, adv, records, out/'comparison.png')
        print(f"Saved {len(selected)} successful examples: {out/'comparison.png'}")
    if len(selected) < 2:
        print(f"Test set exhausted: found {len(selected)}/2 successful attacks.")
    print(f"Report: {out/'predictions.json'}")



if __name__ == '__main__':
    main()
