"""Stage II: adapt each domain independently with CPCL and FACL."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from adaptation import image_list, load_model, parser, source_id, write_csv
from dataloaders.RIGA_dataloader import RIGA_labeled_set
from losses.cpcl import cpcl
from losses.facl import facl
from utils.lr import adjust_learning_rate


def target_dataset(args, domain, fingerprint):
    directory = args.output / domain / 'afec'
    info = json.loads((directory / 'generation.json').read_text())
    if info['domain'] != domain or info['source_sha256'] != fingerprint:
        raise ValueError(f'Wrong source checkpoint or domain for {directory}')
    with (directory / 'pseudo.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    images = image_list(args.root, domain)
    if [row['image'] for row in rows] != images:
        raise ValueError('Pseudo-label manifest differs from the unlabeled split.')
    masks = []
    for row in rows:
        expected = 'masks/' + Path(row['image']).name
        path = directory / expected
        if row['mask'] != expected or not path.is_file():
            raise ValueError(f'Unexpected or missing pseudo-mask: {path}')
        masks.append(str(path.resolve()))
    return RIGA_labeled_set(args.root, images, masks)


def augment(images):
    # Photometric transforms preserve alignment with the same Y_t in Eq. 14.
    gain = images.new_empty(len(images), 1, 1, 1).uniform_(0.7, 1.5)
    return images * gain + 0.05 * torch.randn_like(images)


def view_loss(model, images, masks, priors, args, amp):
    with torch.autocast(images.device.type, enabled=amp):
        logits, features = model(images, mfeat=True)
    clinical = cpcl(logits, masks, priors)
    contrast = facl(features, masks, args.anchors, args.temperature)
    # Eq. 10 averages the two contrastive terms. Eq. 14 sums the clinical terms.
    total = clinical + 0.5 * args.eta * contrast
    return total, clinical.detach(), contrast.detach()


def train_epoch(model, loader, optimizer, scaler, args, epoch):
    model.train()
    lr = adjust_learning_rate(optimizer, epoch, args.lr, args.epochs)
    sums = torch.zeros(3, device=args.device)
    for images, masks, _, weights in loader:
        images = images.to(args.device)
        masks = masks.to(args.device)
        priors = torch.stack(weights, dim=1).to(args.device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        # Accumulate both views before the single update to reduce peak memory.
        for view in (images, augment(images)):
            loss, clinical, contrast = view_loss(model, view, masks, priors, args, scaler.is_enabled())
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite objective at epoch {epoch + 1}')
            scaler.scale(loss).backward()
            sums += len(images) * torch.stack((loss.detach(), clinical, 0.5 * contrast))
        scaler.step(optimizer)
        scaler.update()
    total, clinical, contrast = (sums / len(loader.dataset)).tolist()
    return dict(epoch=epoch + 1, lr=lr, total=total, cpcl=clinical, facl=contrast)


def adapt(args, domain, fingerprint):
    dataset = target_dataset(args, domain, fingerprint)
    directory = args.output / domain
    latest = directory / 'latest.model'
    final = directory / 'model.model'
    settings = {key: vars(args)[key] for key in
                ('seed', 'batch_size', 'epochs', 'lr', 'anchors', 'temperature', 'eta', 'fp32')}
    settings.update(domain=domain, source_sha256=fingerprint,
                    manifest_sha256=source_id(directory / 'afec' / 'pseudo.csv'))
    if final.exists():
        if not args.resume:
            raise FileExistsError(f'{final} exists. Choose a new --output.')
        completed = torch.load(final, map_location='cpu', weights_only=True)
        if completed['settings'] != settings or completed['epoch'] != args.epochs:
            raise ValueError(f'Conflicting completed run for {domain}')
        print(f'{domain} already complete. Skipping.')
        return
    if latest.exists() and not args.resume:
        raise FileExistsError(f'Use --resume to continue {latest}.')

    torch.manual_seed(args.seed)
    model = load_model(args.source, args.device, add_embedding=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.99, nesterov=True)
    amp = torch.device(args.device).type == 'cuda' and not args.fp32
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    history = []
    if latest.exists():
        checkpoint = torch.load(latest, map_location='cpu', weights_only=True)
        if checkpoint['settings'] != settings:
            raise ValueError(f'Incompatible resume settings for {domain}')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        history = checkpoint['history']
        del checkpoint

    for epoch in range(len(history), args.epochs):
        random.seed(args.seed + epoch)
        np.random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        record = train_epoch(model, loader, optimizer, scaler, args, epoch)
        history.append(record)
        print(domain, record, flush=True)
        temporary = directory / 'latest.tmp'
        torch.save(dict(epoch=epoch + 1, model_state_dict=model.state_dict(),
                        optimizer_state_dict=optimizer.state_dict(), scaler_state_dict=scaler.state_dict(),
                        settings=settings, history=history), temporary)
        temporary.replace(latest)
    write_csv(directory / 'training.csv', history)
    latest.replace(final)


def main():
    cli = parser(__doc__)
    cli.add_argument('--epochs', type=int, default=100)
    cli.add_argument('--lr', type=float, default=0.001)
    cli.add_argument('--anchors', type=int, default=128)
    cli.add_argument('--temperature', type=float, default=0.1)
    cli.add_argument('--eta', type=float, default=0.1)
    cli.add_argument('--fp32', action='store_true')
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    if args.epochs < 1 or args.anchors < 3 or args.lr <= 0 or args.temperature <= 0 or args.eta < 0:
        cli.error('Check epochs, learning rate, anchor count, temperature and eta.')
    fingerprint = source_id(args.source)
    for domain in args.domains:
        adapt(args, domain, fingerprint)


if __name__ == '__main__':
    main()
