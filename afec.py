"""Adaptive feature enhancement clustering for optic cup pseudo-labels."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import gaussian_kde

from utils.util import sigmoid_entropy


def enhancement_maps(logits, features):
    # The last decoder features are at half the output resolution.
    probability = logits[:, 1:2].sigmoid()
    entropy = sigmoid_entropy(probability)
    low = entropy.amin(dim=(-2, -1), keepdim=True)
    high = entropy.amax(dim=(-2, -1), keepdim=True)
    entropy = (entropy - low) / (high - low).clamp_min(1e-7)
    return F.interpolate(torch.cat([probability, entropy], dim=1),
                         size=features.shape[-2:], mode='area').chunk(2, dim=1)


def discrepancy(head, logits, features, probability, entropy):
    # Eqs. 1-2. Decode the first enhanced map using the frozen output head.
    enhanced = head(features * (entropy + probability))
    changed = (enhanced[:, 1] > 0) != (logits[:, 1] > 0)
    return 255 * changed.float().mean(dim=(1, 2))


def select_gate(values, small=3.0, large=0.6):
    """Estimate the domain ADI mode. A larger mode signals a larger shift."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or not len(values):
        raise ValueError('Expected finite ADI values')
    if np.ptp(values) < 1e-8:
        mode = float(values[0])
    else:
        grid = np.linspace(values.min(), values.max(), 1024)
        mode = float(grid[gaussian_kde(values)(grid).argmax()])
    return mode, small if mode <= (small + large) / 2 else large


def lloyd(pixels, background, foreground, iterations):
    """Minimize Eq. 7 for a pair of initial centers, returning labels and inertia."""
    total = pixels.sum(0)
    previous = None
    for _ in range(iterations):
        # Equivalent to comparing squared Euclidean distances without NxCx2 storage.
        threshold = (foreground.square().sum() - background.square().sum()) / 2
        assigned = pixels @ (foreground - background) > threshold
        if previous is not None and torch.equal(previous, assigned):
            break
        count = assigned.sum()
        if count == 0 or count == len(pixels):
            return None, float('inf')
        previous = assigned
        mass = assigned.float() @ pixels
        foreground = mass / count
        background = (total - mass) / (len(pixels) - count)

    # The sum of squared pixel norms is constant across initializations.
    objective = -(foreground @ mass + background @ (total - mass))
    return assigned, objective.item()


def cluster_cup(features, probability, entropy, kernel, cutoff, iterations):
    pixels = features.flatten(1).T
    p = probability.flatten()
    reliable = (entropy.flatten() <= cutoff) & (p < 0.5)
    fallback = probability > 0.5
    if not reliable.any() or not fallback.any():
        return fallback
    background = pixels[reliable].mean(0)
    # ConvTranspose2d stores [in_channels, out_channels, kH, kW].
    foreground = kernel[:, 1].sum(dim=(-2, -1))
    assigned, score = lloyd(pixels, background, foreground, iterations)

    # Compare the explicit Eqs. 5-6 seeds with one K-means++ restart.
    first = pixels[torch.randint(len(p), (), device=p.device)]
    distances = (pixels - first).square().sum(1)
    if distances.sum() > 0:
        second = pixels[torch.multinomial(distances, 1)[0]]
        alternate, other_score = lloyd(pixels, first, second, iterations)
        if other_score < score:
            assigned = alternate
    if assigned is None:
        return fallback
    # Resolve cluster identity by the mean source cup confidence.
    if p[assigned].mean() < p[~assigned].mean():
        assigned = ~assigned
    return assigned.reshape_as(probability)


def pseudo_masks(head, logits, features, adi, gate, args):
    probability, entropy = enhancement_maps(logits, features)
    for i, value in enumerate(adi):
        p, e = probability[i, 0], entropy[i, 0]
        # Eqs. 3-4 select the enhancement independently for each image.
        scale = p + e + 1 if value > gate else p + args.balance * e
        clustered = cluster_cup(features[i] * scale, p, e, head.weight,
                                args.entropy_cutoff, args.iterations)
        disc = logits[i, 0] > 0
        cup = F.interpolate(clustered[None, None].float(), size=disc.shape,
                            mode='nearest')[0, 0].bool()
        # Section 4.4 keeps the source disc and clusters only the cup.
        mask = disc.to(torch.uint8) * 255
        mask[disc & cup] = 128
        yield mask.cpu().numpy()
