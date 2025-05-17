import math
from functools import reduce
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


class UniformMissingnessDataset(Dataset):
    """
    Generates missing data in the given dataset (assumes the given dataset is fully-observed).
    The missingness is denoted by adding additional tensor M,
    whose size is the same as X.

    Kwargs:
        target_idx:         If the dataset returns tuples, then this should be the index
                            of the target data in the tuple for which the missing mask is added.
        total_miss:         Total fraction of values to be made missing.
        dims_missing_idx:   Which dimensions should have missingness.
    """
    def __init__(self,
                 *,
                 target_idx: int = 0,
                 total_miss: float = 0.00,
                 dims_missing_idx: List[int] = [-1,],
                 ):
        super().__init__()
        self.target_idx = target_idx
        self.miss_mask_idx = target_idx + 1
        self.total_miss = total_miss
        self.dims_missing_idx = dims_missing_idx

    def setup(self, dataset, *, ref_missingnessprovider: Dataset = None, rng: torch.Generator = None):
        self.dataset = dataset

        data = self._get_target_data()
        self.miss_mask = self.generate_uniform_mask(data, rng=rng)

    def _get_target_data(self):
        data = self.dataset[:]
        if isinstance(data, tuple):
            # Get the data for which the missing masks are generated
            data = data[self.target_idx]

        # if isinstance(data, np.ndarray):
        #     data = torch.tensor(data)

        return data

    def generate_uniform_mask(self, data, *, rng: torch.random.Generator):
        # Works for PyTorch and Numpy
        shape = np.array(data.shape)[[0,] + self.dims_missing_idx]
        total_values = reduce(lambda x, y: x*y, shape, 1)

        # Generate appropriate number of missing values
        miss_mask = torch.ones(total_values, dtype=torch.bool)
        miss_mask[:int(self.total_miss*total_values)] = 0

        # Randomise mask
        rand_idx = torch.randperm(total_values, generator=rng)
        miss_mask = miss_mask[rand_idx]

        return miss_mask.numpy().reshape(shape)

    def __getitems__(self, idx):
        # This method enables using batched data loaders, which can be much faster then the standard data loader.
        return self.__getitem__(idx)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        miss_mask = self.miss_mask[idx]
        if isinstance(data, tuple):
            # Insert missingness mask after the target_idx tensor to which it corresponds
            data = (data[:self.target_idx+1]
                    + (miss_mask,)
                    + data[self.target_idx+1:])
        else:
            data = (data, miss_mask)

        return data

    def __setitem__(self, key, value):
        self.dataset[key] = value

    def __len__(self):
        return len(self.dataset)




class UniformMissingnessOnIncompleteDataset(Dataset):
    """
    Given an incomplete dataset, generates synthetic missingness (e.g. for testing).
    The missingness is denoted by adding additional tensor M,
    whose size is the same as X.

    Kwargs:
        true_miss_idx:         If the dataset returns tuples, then this should be the index
                               of the target data in the tuple for which the missing mask is added.
        miss_fraction:            Total fraction of observed values to be made missing.
    """
    def __init__(self,
                 *,
                 true_miss_idx: int = 0,
                 miss_fraction: float = 0.00,
                 ):
        super().__init__()
        self.true_miss_idx = true_miss_idx
        self.miss_mask_idx = true_miss_idx + 1
        self.miss_fraction = miss_fraction

    def setup(self, dataset, *, ref_missingnessprovider: Dataset = None, rng: torch.Generator = None):
        self.dataset = dataset

        true_miss = self._get_true_miss()
        self.miss_mask = self.generate_uniform_mask(true_miss, rng=rng)

    def _get_true_miss(self):
        true_miss = self.dataset[:]
        if isinstance(true_miss, tuple):
            # Get the data for which the missing masks are generated
            true_miss = true_miss[self.true_miss_idx]

        # if isinstance(true_miss, np.ndarray):
        #     true_miss = torch.tensor(true_miss)

        return true_miss

    def generate_uniform_mask(self, true_miss, *, rng: torch.random.Generator):
        shape = true_miss.shape
        true_miss = true_miss.reshape(true_miss.shape[0], -1)

        # For each data-point make the self.miss_fraction of observed values missing
        miss_mask = np.ones_like(true_miss)*true_miss
        if self.miss_fraction > 0:
            for i in range(len(true_miss)):
                true_miss_i = torch.tensor(true_miss[i], dtype=torch.float)
                num_obs_indices = true_miss_i.sum().to(torch.int32)
                if num_obs_indices.item() > 0:
                    miss_idx_i = torch.multinomial(true_miss_i, math.ceil(num_obs_indices*self.miss_fraction), replacement=False, generator=rng)
                else:
                    miss_idx_i = []
                miss_mask[i, miss_idx_i] = 0
        miss_mask = miss_mask.reshape(shape)

        return miss_mask

    def __getitem__(self, idx):
        data = self.dataset[idx]
        miss_mask = self.miss_mask[idx]
        if isinstance(data, tuple):
            # Insert missingness mask after the true_miss_idx tensor to which it corresponds
            data = (data[:self.true_miss_idx+1]
                    + (miss_mask,)
                    + data[self.true_miss_idx+1:])
        else:
            data = (data, miss_mask)

        return data

    def __setitem__(self, key, value):
        self.dataset[key] = value

    def __len__(self):
        return len(self.dataset)
