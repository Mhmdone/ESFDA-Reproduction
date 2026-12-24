"""Evaluate the frozen source and adapted checkpoints on the RIGA+ test split."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from adaptation import image_list, load_model, parser, source_id, write_csv
from dataloaders.RIGA_dataloader import RIGA_labeled_set


# Table 1, in OD / OC order.
REFERENCE = {
    'BASE1': {'source': (0.9470, 0.8204), 'adapted': (0.9544, 0.8609)},
    'BASE2': {'source': (0.8973, 0.7084), 'adapted': (0.9422, 0.8606)},
    'BASE3': {'source': (0.9285, 0.7891), 'adapted': (0.9515, 0.8734)},
}


def dice(prediction, truth):
    intersection = (prediction & truth).sum((-2, -1))
    size = prediction.sum((-2, -1)) + truth.sum((-2, -1))
    if (size == 0).any():
        raise ValueError('Undefined Dice for two empty masks')
    return 2 * intersection.double() / size


@torch.inference_mode()
def evaluate(model, args, domain):
    images = image_list(args.root, domain, labeled=True)
    masks = [name.replace('RIGA/', 'RIGA-mask/').replace('.tif', '-1.tif') for name in images]
    dataset = RIGA_labeled_set(args.root, images, masks)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    model.eval()
    scores = []
    for data, truth, _, _ in loader:
        logits = model(data.to(args.device)).cpu()
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite network output')
        # Match the source notebook and Validate.py: cup is part of the disc.
        cup = logits[:, 1] > 0
        disc = (logits[:, 0] > 0) | cup
        od = dice(disc, truth[:, 0] > 0)
        oc = dice(cup, truth[:, 0] == 2)
        scores.extend(zip(od.tolist(), oc.tolist()))
    return images, np.asarray(scores)


def main():
    cli = parser(__doc__)
    cli.set_defaults(batch_size=4)
    args = cli.parse_args()
    fingerprint = source_id(args.source)
    summary = []
    for domain in args.domains:
        directory = args.output / domain
        target = directory / 'model.model'
        model = load_model(target, args.device, expected_source=fingerprint, domain=domain)
        images, adapted = evaluate(model, args, domain)
        del model
        _, source = evaluate(load_model(args.source, args.device), args, domain)
        rows = [dict(image=image, source_od=s[0], source_oc=s[1], adapted_od=a[0], adapted_oc=a[1])
                for image, s, a in zip(images, source, adapted)]
        write_csv(directory / 'per_image.csv', rows)
        for stage, values in [('source', source), ('adapted', adapted)]:
            reference = REFERENCE[domain][stage]
            od, oc = values.mean(0)
            od_std, oc_std = values.std(0, ddof=1)
            row = dict(domain=domain, stage=stage, n=len(images), od=od, oc=oc,
                       od_std=od_std, oc_std=oc_std, mean=values.mean(),
                       paper_od=reference[0], paper_oc=reference[1],
                       delta_od_pp=100 * (od - reference[0]), delta_oc_pp=100 * (oc - reference[1]),
                       gain_vs_source_pp=100 * (values.mean() - source.mean()))
            print(f'{domain} {stage}: OD {od:.4f}, OC {oc:.4f}, mean {values.mean():.4f}')
            summary.append(row)
    write_csv(args.output / ('comparison_' + '_'.join(args.domains) + '.csv'), summary)


if __name__ == '__main__':
    main()
