"""
    Single place that defines where the prepared dataset pickles live
    (paths are relative to the repo root, i.e. where main_*.py is run from):

        ZINC         ../datasets/molecules/ZINC.pkl
        SBM_PATTERN  ../datasets/SBMs/SBM_PATTERN.pkl
        SBM_CLUSTER  ../datasets/SBMs/SBM_CLUSTER.pkl
        MNIST        ../datasets/superpixels/MNIST.pkl
        CIFAR10      ../datasets/superpixels/CIFAR10.pkl
        PASCALVOC    ../datasets/LRGB/PASCALVOC.pkl
        COCO         ../datasets/LRGB/COCO.pkl
"""
import os

DATA_ROOT = '../datasets'

# dataset name used in the code / configs  ->  sub-folder of DATA_ROOT
_SUBDIRS = {
    'ZINC': 'molecules',
    'SBM_PATTERN': 'SBMs',
    'SBM_CLUSTER': 'SBMs',
    'MNIST': 'superpixels',
    'CIFAR10': 'superpixels',
    'PASCALVOC': 'LRGB',
    'COCO': 'LRGB',
}


def dataset_path(name):
    if name not in _SUBDIRS:
        raise KeyError("Unknown dataset '{}'; add it to _SUBDIRS in data/paths.py".format(name))
    path = os.path.join(DATA_ROOT, _SUBDIRS[name], name + '.pkl')
    if not os.path.isfile(path):
        raise FileNotFoundError("Dataset file not found: {}".format(os.path.abspath(path)))
    return path
