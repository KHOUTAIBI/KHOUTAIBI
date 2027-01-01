"""Linear probes for the MVA ContrastiveLearning practical.

Run with python simclr_probe.py PATH_TO_stl10_binary PATH_TO_CHECKPOINT.
Use the official STL-10 binary splits and the course ResNet-18 checkpoint from
https://drive.google.com/uc?id=13_ZueA9mqh17GvYVkfU_Yokg3z065rKG
Its metadata says epoch 50 despite the filename. Torchvision supplies the
ImageNet baseline. This completes the evaluation separately from the notebook.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

COUNTS = np.array([5, 10, 20, 50, 100, 200, 500])
MODELS = ['SimCLR', 'ImageNet']
DATA = Path(__file__).resolve().parent / 'data'
CHECKSUM = '3c8bb441c12c554077d21ed753d10ed0abd1c12f1345c1c4be3613d6deb959b2'


def encode(root, checkpoint, name):
    import torch
    from torchvision.models import resnet18, ResNet18_Weights

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if name == 'ImageNet' else None)
    net.fc = torch.nn.Identity()
    if name == 'SimCLR':
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError('Unexpected course checkpoint')
        weights = torch.load(checkpoint, weights_only=True, map_location='cpu')['state_dict']
        net.load_state_dict({k: v for k, v in weights.items() if not k.startswith('fc.')}, strict=True)
    net.eval().to(memory_format=torch.channels_last)
    with torch.inference_mode():
        for split, n in [('train', 5000), ('test', 8000)]:
            x = np.memmap(root / f'{split}_X.bin', mode='r', dtype='uint8', shape=(n, 3, 96, 96))
            out = np.empty((n, 512), dtype=np.float32)
            for i in range(0, n, 32):
                # STL-10 stores each channel in column-major order.
                b = torch.tensor(x[i:i+32].transpose(0, 3, 2, 1)).float() / 255
                b = (b - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
                out[i:i+32] = net(b.permute(0, 3, 1, 2)).numpy()
            yield out


def probe(root, train, test):
    """Nested stratified subsets, paired across encoders. No test-set tuning."""
    y, target = [np.fromfile(root / f'{s}_y.bin', dtype='uint8') for s in ('train', 'test')]
    if not (np.all(np.bincount(y)[1:] == 500) and np.all(np.bincount(target)[1:] == 800)):
        raise ValueError('Expected the balanced STL-10 splits')
    train, test = normalize(train.astype(float)), normalize(test.astype(float))
    scores = np.empty((5, len(COUNTS)), dtype=int)
    with threadpool_limits(limits=1):
        for seed in range(len(scores)):
            rng = np.random.default_rng(seed)
            order = np.array([rng.permutation(np.flatnonzero(y == c)) for c in range(1, 11)])
            for j, count in enumerate(COUNTS):
                if count == 500 and seed:
                    scores[seed, j] = scores[0, j]
                    continue
                ids = np.sort(order[:, :count].ravel())
                model = LogisticRegression(C=10, max_iter=1000, tol=1e-6).fit(train[ids], y[ids])
                scores[seed, j] = np.sum(model.predict(test) == target)
                if count == 500:
                    print('Full split train and test accuracy', model.score(train, y), scores[seed, j] / len(target))
    print('Mean test accuracy (%)', scores.mean(axis=0) / 80)
    return scores


def export(scores):
    np.savez_compressed(DATA / 'simclr.npz', correct=np.stack(scores), counts=COUNTS,
                        models=MODELS, test_size=8000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    export([probe(args.root, *encode(args.root, args.checkpoint, name)) for name in MODELS])
