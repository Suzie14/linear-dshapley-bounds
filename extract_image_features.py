"""Features of CIFAR-10 and MNIST, as in Kwon et al. (2021): penultimate layer of a ResNet18 pre-trained on
ImageNet, then the first 32 principal components.

The images are resized to 224 x 224 (MNIST is repeated on the three channels) and normalized with the
ImageNet statistics. The principal components are fitted on the training split, and the training and test
splits are both projected. Writes data/cifar10_resnet18_pca32.npz and data/mnist_resnet18_pca32.npz,
with the ten original labels (a few minutes on a GPU; needs torch and torchvision, see README.md).

    python extract_image_features.py --cifar10 DIR --mnist DIR

DIR is the root of the torchvision data set (it contains cifar-10-batches-py, or MNIST/raw). The data
sets are downloaded there by torchvision when they are missing; the default root is data/raw.
"""
import argparse
import time

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from dshap.config import DATA_DIR

N_COMPONENTS = 32
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def three_channels(image):
    """Grey image repeated on the three channels (a module-level function, for the data loader workers)."""
    return image.expand(3, -1, -1)


def device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def splits(name, root):
    """Training and test splits as torchvision data sets, transformed for the ResNet18."""
    steps = [transforms.ToTensor(), transforms.Resize(224, antialias=True)]
    if name == 'mnist':
        steps.append(three_channels)
    transform = transforms.Compose(steps + [transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    loader = datasets.CIFAR10 if name == 'cifar10' else datasets.MNIST
    return [loader(root, train=train, transform=transform, download=True) for train in (True, False)]


@torch.no_grad()
def penultimate(model, dataset, dev, batch_size=256):
    """512 outputs of the global average pooling of every image, and the labels."""
    features, labels = [], []
    for images, y in DataLoader(dataset, batch_size=batch_size, num_workers=4):
        features.append(model(images.to(dev)).float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(features), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    for name in ('cifar10', 'mnist'):
        parser.add_argument(f'--{name}', default=DATA_DIR / 'raw', help=f'root of the {name} data set')
    roots = vars(parser.parse_args())
    dev = device()
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(dev)
    for name, root in roots.items():
        start = time.perf_counter()
        (X_train, y_train), (X_test, y_test) = (penultimate(model, split, dev) for split in splits(name, root))
        pca = PCA(N_COMPONENTS, svd_solver='full').fit(X_train)
        path = DATA_DIR / f'{name}_resnet18_pca{N_COMPONENTS}.npz'
        np.savez_compressed(path, X_train=pca.transform(X_train).astype(np.float32), y_train=y_train.astype(np.uint8),
                            X_test=pca.transform(X_test).astype(np.float32), y_test=y_test.astype(np.uint8))
        print(f'{name}: {len(X_train)} + {len(X_test)} images on {dev}, {time.perf_counter() - start:.0f} s, '
              f'{pca.explained_variance_ratio_.sum():.1%} of the variance in {N_COMPONENTS} components; '
              f'{path} written', flush=True)


if __name__ == '__main__':
    main()
