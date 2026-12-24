"""Clinical prior guided segmentation loss for one view (Eqs. 11-14)."""
import torch

from utils.loss import DiceLoss, smooth_loss


def cpcl(logits, masks, priors):
    # The RIGA loader computes separate S/E weights from the pseudo-mask.
    targets = torch.cat((masks > 0, masks == 2), dim=1).float()
    probabilities = logits.float().sigmoid()
    dice = DiceLoss()
    loss = 0.0
    for channel in (0, 1):
        target = targets[:, channel]
        prediction = probabilities[:, channel]
        weight = priors[:, channel].float()
        loss = loss + dice(prediction, target, weight)
        loss = loss + smooth_loss(target, prediction, weight)
    return loss
