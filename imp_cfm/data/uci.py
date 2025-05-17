
import os
import os.path

import numpy as np
import torch
import torch.utils.data as data

from imp_cfm.data.fetch_uci import dataset_loader as uci_dataset_loader


def load_and_split_dataset(root, dataset):
    data, targets, bin_x_idx, cat_x_idx, int_x_idx, target_type = uci_dataset_loader(root, dataset)

    # Whiten data
    data = (data - data.mean(axis=0))/ data.std(axis=0, ddof=1)
    data = data.astype(np.float32)

    targets = targets.astype(np.float32)

    seed = 20221015 # This makes sure that the split into train/val/test is always the same
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(data), axis=0)
    data = data[perm]
    targets = targets[perm]

    # Split samples
    data_train = data[:int(len(data)*0.85)]
    data_val = data[int(len(data)*0.85):int(len(data)*0.9)]
    data_test = data[int(len(data)*0.9):]

    targets_train = targets[:int(len(data)*0.85)]
    targets_val = targets[int(len(data)*0.85):int(len(data)*0.9)]
    targets_test = targets[int(len(data)*0.9):]

    return (data_train, data_val, data_test,
            targets_train, targets_val, targets_test,
            bin_x_idx, cat_x_idx, int_x_idx, target_type)


class UCIDataset(data.Dataset):
    """
    A simple UCI dataset wrapper
    """

    def __init__(self,
                 root: str,
                 dataset: str,
                 *,
                 return_targets: bool = False):
        """
        Args:
            root:           root directory that contains all data
            dataset:        dataset name

        Kwargs:
            return_targets: whether to return targets
        """
        super().__init__()

        self.root = os.path.join(os.path.expanduser(root), 'uci')
        self.dataset = dataset
        self.return_targets = return_targets

    def setup(self, split, *, rng: torch.Generator = None):
        # Load UCI dataset
        train, val, test, targets_train, targets_val, targets_test, \
            self.bin_x_idxs, self.cat_x_idxs, self.int_x_idxs, self.targets_type \
                = load_and_split_dataset(self.root, self.dataset)
        if split == 'train':
            self.data = train
        elif split == 'val':
            self.data = val
        elif split == 'test':
            self.data = test

        if self.return_targets:
            if split == 'train':
                self.targets = targets_train
            elif split == 'val':
                self.targets = targets_val
            elif split == 'test':
                self.targets = targets_test

    def __getitems__(self, indices):
        """
        This method enables using batched data loaders, which can be much faster then the standard data loader.
        Args:
            indices: indices of samples
        Returns:
            x: dataset samples
        """
        return self.__getitem__(indices)

    def __getitem__(self, index):
        """
        Args:
            index: index of sample
        Returns:
            x: dataset sample
        """
        if self.return_targets:
            return self.data[index], self.targets[index]
        return self.data[index]

    def __len__(self):
        return self.data.shape[0]

