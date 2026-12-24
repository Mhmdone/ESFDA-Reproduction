import math
from os.path import join

from torch.utils import data
import numpy as np
from PIL import Image, ImageFilter

EPS = 1e-7


def center_coordinates(binary_segmentation):
    binary_segmentation = np.asarray(binary_segmentation, dtype=np.bool_)

    vertical_axis_diameter = np.sum(binary_segmentation, axis=0)
    y = np.argmax(vertical_axis_diameter)

    Horizontal_axis_diameter = np.sum(binary_segmentation, axis=1)
    x = np.argmax(Horizontal_axis_diameter)

    return x, y


def compactness_weight(region):
    """Eqs. 11-13 using the original RIGA boundary and center conventions."""
    area = np.count_nonzero(region)
    if area == 0:
        return 0.0
    binary = Image.fromarray(region.astype(np.uint8) * 255)
    edge = np.asarray(binary.filter(ImageFilter.FIND_EDGES))
    rows, cols = np.where(edge == 255)
    perimeter = len(rows)
    if perimeter < 2:
        return 0.0
    row, col = center_coordinates(region)
    distances = np.hypot(rows - row, cols - col)
    # The printed Eq. 12 omits the square. Follow the released loader.
    edge_prior = distances.std() / math.sqrt(perimeter)
    if edge_prior <= EPS:
        return 0.0
    spatial_prior = 4 * math.pi * area / perimeter**2
    return spatial_prior / (edge_prior + EPS)


def calculateCompact(image):
    labels = np.asarray(image)
    return [compactness_weight((labels == 255) | (labels == 128)),
            compactness_weight(labels == 128)]


class RIGA_labeled_set(data.Dataset):
    def __init__(self, root, img_list, label_list, target_size=(512, 512), img_normalize=True):
        super().__init__()
        self.root = root
        self.img_list = img_list
        self.label_list = label_list
        self.len = len(img_list)
        self.target_size = target_size
        self.img_normalize = img_normalize

    def __len__(self):
         return self.len

    def __getitem__(self, item):
        img_file = join(self.root, self.img_list[item])
        label_file = join(self.root, self.label_list[item])
        img = Image.open(img_file)
        label = Image.open(label_file)
        img = img.resize(self.target_size)
        label = label.resize(self.target_size, resample=Image.NEAREST)
        weight = calculateCompact(label)
        img_npy = np.array(img).transpose(2, 0, 1).astype(np.float32)
        if self.img_normalize:
            for i in range(img_npy.shape[0]):
                img_npy[i] = (img_npy[i] - img_npy[i].mean()) / max(img_npy[i].std(), EPS)
        label_npy = np.array(label)
        mask = np.zeros_like(label_npy)
        mask[label_npy > 0] = 1
        mask[label_npy == 128] = 2
        return img_npy, mask[np.newaxis], img_file, weight


class RIGA_unlabeled_set(data.Dataset):
    def __init__(self, root, img_list, target_size=(512, 512), img_normalize=True):
        super().__init__()
        self.root = root
        self.img_list = img_list
        self.len = len(img_list)
        self.target_size = target_size
        self.img_normalize = img_normalize

    def __len__(self):
        return self.len

    def __getitem__(self, item):
        img_file = join(self.root, self.img_list[item])
        img = Image.open(img_file)
        img = img.resize(self.target_size)
        img_npy = np.array(img).transpose(2, 0, 1).astype(np.float32)
        if self.img_normalize:
            for i in range(img_npy.shape[0]):
                img_npy[i] = (img_npy[i] - img_npy[i].mean()) / max(img_npy[i].std(), EPS)
        return img_npy, None, img_file
