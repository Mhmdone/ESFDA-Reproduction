"""Feature-aware contrastive loss (Eqs. 8-10)."""
import torch
import torch.nn.functional as F


def anchor_loss(vectors, labels, temperature):
    """Average each positive against the same set of negatives, excluding self."""
    vectors = F.normalize(vectors.float(), dim=-1)
    scores = torch.bmm(vectors, vectors.transpose(1, 2)) / temperature
    same = labels[:, :, None] == labels[:, None, :]
    positives = same & ~torch.eye(labels.size(1), dtype=torch.bool, device=labels.device)
    # A finite floor keeps gradients defined for single-class images.
    negatives = scores.masked_fill(same, torch.finfo(scores.dtype).min)
    log_neg = negatives.logsumexp(dim=-1, keepdim=True)
    terms = F.softplus(log_neg - scores)
    counts = positives.sum(-1)
    valid = (counts > 0) & (~same).any(-1)
    per_anchor = (terms * positives).sum(-1) / counts.clamp_min(1)
    return (per_anchor * valid).sum() / valid.sum().clamp_min(1)


def facl(features, masks, anchors, temperature):
    # Sample without replacement on the embedding grid. Equal class mass keeps
    # the small cup from being overwhelmed by retinal background.
    labels = F.interpolate(masks.float(), size=features.shape[-2:], mode='nearest')
    labels = labels.flatten(1).long()
    counts = torch.zeros(len(labels), 3, device=labels.device)
    counts.scatter_add_(1, labels, torch.ones_like(labels, dtype=torch.float))
    weights = counts.gather(1, labels).reciprocal()
    indices = torch.multinomial(weights, min(anchors, labels.size(1)))
    vectors = features.flatten(2).transpose(1, 2)
    sampled = vectors.gather(1, indices[..., None].expand(-1, -1, vectors.shape[-1]))
    return anchor_loss(sampled, labels.gather(1, indices), temperature)
