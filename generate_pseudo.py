"""Stage I: produce immutable, domain-specific pseudo-labels from a source UNet."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torch.utils.data import DataLoader

from adaptation import image_list, load_model, parser, source_id, write_csv
from afec import discrepancy, enhancement_maps, pseudo_masks, select_gate
from dataloaders.RIGA_dataloader import RIGA_unlabeled_set


def collate_images(batch):
    return torch.stack([torch.from_numpy(image) for image, _, _ in batch])


@torch.inference_mode()
def generate(args, model, domain, fingerprint):
    torch.manual_seed(args.seed)
    images = image_list(args.root, domain)
    folder = args.output / domain
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'afec'
    if target.exists():
        raise FileExistsError(f'{target} exists. Choose a new --output for a new run.')
    loader = DataLoader(RIGA_unlabeled_set(args.root, images), batch_size=args.batch_size,
                        num_workers=args.workers, collate_fn=collate_images)
    # Two passes keep GPU and host memory independent of the dataset size.
    adi = []
    for batch in loader:
        logits, features = model(batch.to(args.device), rfeat=True)
        p, e = enhancement_maps(logits, features)
        adi.extend(discrepancy(model.up5, logits, features, p, e).tolist())
    mode, threshold = select_gate(adi)
    if args.gate is not None:
        threshold = args.gate
    print(f'{domain}: {len(images)} images, ADI mode {mode:.4f}, gate {threshold}', flush=True)

    rows = []
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / 'afec'
        (stage / 'masks').mkdir(parents=True)
        for batch in loader:
            logits, features = model(batch.to(args.device), rfeat=True)
            values = adi[len(rows):len(rows) + len(batch)]
            for mask, value in zip(pseudo_masks(model.up5, logits, features, values, threshold, args), values):
                image = images[len(rows)]
                filename = 'masks/' + Path(image).name
                Image.fromarray(mask).save(stage / filename)
                rows.append(dict(image=image, mask=filename, adi=value,
                                 equation=3 if value > threshold else 4,
                                 disc_pixels=int((mask > 0).sum()), cup_pixels=int((mask == 128).sum())))
        if len(rows) != len(images) or not any(row['cup_pixels'] for row in rows):
            raise ValueError(f'Incomplete or empty cup predictions for {domain}. Check source weights.')
        write_csv(stage / 'pseudo.csv', rows)
        info = dict(domain=domain, source_sha256=fingerprint, mode=mode, gate=threshold,
                    balance=args.balance, entropy_cutoff=args.entropy_cutoff,
                    iterations=args.iterations, seed=args.seed)
        (stage / 'generation.json').write_text(json.dumps(info, indent=2))
        stage.rename(target)
    print(f'Saved {target}. Empty cups: {sum(r["cup_pixels"] == 0 for r in rows)}')


def main():
    cli = parser(__doc__)
    cli.set_defaults(batch_size=4)
    cli.add_argument('--balance', type=float, default=0.5)
    cli.add_argument('--gate', type=float, help='Override the KDE-selected ADI threshold')
    cli.add_argument('--entropy-cutoff', type=float, default=0.5)
    cli.add_argument('--iterations', type=int, default=30)
    args = cli.parse_args()
    if not 0 <= args.entropy_cutoff <= 1 or not 0 <= args.balance <= 1 or args.iterations < 1:
        cli.error('Check entropy cutoff, balance and iteration count.')
    if args.gate is not None and not 0 <= args.gate <= 255:
        cli.error('ADI gate must be in [0, 255].')
    fingerprint = source_id(args.source)
    model = load_model(args.source, args.device).eval().requires_grad_(False)
    for domain in args.domains:
        generate(args, model, domain, fingerprint)


if __name__ == '__main__':
    main()
