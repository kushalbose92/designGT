"""
    File to load dataset based on user control from main file
"""
# Dataset modules are imported lazily so that e.g. ZINC/SBM runs do not need
# torch_geometric (only required by the LRGB loader).


def LoadData(DATASET_NAME):
    """
        This function is called in the main_xx.py file
        returns:
        ; dataset object
    """
    # handling for (ZINC) molecule dataset
    if DATASET_NAME == 'ZINC':
        from data.molecules import MoleculeDataset
        return MoleculeDataset(DATASET_NAME)

    # handling for SBM datasets
    SBM_DATASETS = ['SBM_CLUSTER', 'SBM_PATTERN']
    if DATASET_NAME in SBM_DATASETS:
        from data.SBMs import SBMsDataset
        return SBMsDataset(DATASET_NAME)

    if DATASET_NAME == 'MNIST' or DATASET_NAME == 'CIFAR10':
        from data.superpixels import SuperPixDataset
        return SuperPixDataset(DATASET_NAME)

    if DATASET_NAME == 'PASCALVOC' or DATASET_NAME == 'COCO':
        from data.lrgb import LRGBDataset
        return LRGBDataset(DATASET_NAME)

    raise ValueError("Unknown dataset: {}".format(DATASET_NAME))
