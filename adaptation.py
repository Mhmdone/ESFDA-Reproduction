"""Shared RIGA+ data and checkpoint conventions for both stages."""
import argparse
import csv
import hashlib
from pathlib import Path

import torch

from networks.unet import UNet


DOMAINS = ('BASE1', 'BASE2', 'BASE3')


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument('--root', type=Path, required=True, help='RIGA+ directory containing the CSVs')
    cli.add_argument('--source', type=Path, required=True, help='ProSFDA model_final.model')
    cli.add_argument('--output', type=Path, default=Path('runs'))
    cli.add_argument('--domains', nargs='+', choices=DOMAINS, default=list(DOMAINS))
    cli.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cli.add_argument('--batch-size', type=int, default=16)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--seed', type=int, default=42)
    return cli


def source_id(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path, device, expected_source=None, domain=None, add_embedding=False):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if expected_source is not None:
        settings = checkpoint.get('settings', {})
        if settings.get('source_sha256') != expected_source or settings.get('domain') != domain:
            raise ValueError(f'Checkpoint does not match the requested source and domain: {path}')
    state = checkpoint['model_state_dict']
    has_embedding = any(key.startswith('embeddingHead.') for key in state)
    model = UNet(pretrained=False, is_embed=has_embedding or add_embedding)
    if add_embedding and not has_embedding:
        # The source has no projection head. Initialize only those extra tensors.
        for key, tensor in model.embeddingHead.state_dict().items():
            state['embeddingHead.' + key] = tensor
    model.load_state_dict(state, strict=True)
    return model.to(device)


def image_list(root, domain, labeled=False):
    """Allow only the expected split and relative paths under its image folder."""
    name = f'MESSIDOR_Base{domain[-1]}'
    folder = 'Labeled' if labeled else 'Unlabeled'
    parent = Path('RIGA', name, folder)
    images = []
    for split in (('train', 'test') if labeled else ('unlabeled',)):
        with (root / f'{name}_{split}.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                path = Path(row['image'])
                if path.parent != parent or path.suffix != '.tif' or not (root / path).is_file():
                    raise ValueError(f'Unexpected or missing image: {path}')
                images.append(path.as_posix())
    if not images or len(images) != len(set(images)):
        raise ValueError(f'Empty or duplicate records in {domain} {folder}')
    return images


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
