
import os
import copy
from typing import Optional, List, Iterable

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import Dataset, IterableDataset, DataLoader, Subset, ConcatDataset, BatchSampler, RandomSampler, SequentialSampler

from imp_cfm.data.fully_missing_data_filter import FullyMissingDataFilter
from imp_cfm.data.dataset_with_indices import DatasetWithIndices


class MissingDataModule(pl.LightningDataModule):
    """
    Missing Data provider module adding synthetic missingness to complete data.

    Args:
        batch_size:                     Size of the training, validation, and test mini-batches.

        dataset:                        Dataset object, it will be copied and setup for each split (train/val/test) separately.
        missingness:                    Missingness object, it will be copied and setup for each split (train/val/test) separately.

        val_dataset:                    Validation dataset object, if None, the dataset argument is used for the validation split.
        test_dataset:                   Test dataset object, if None, the dataset argument is used for the test split.
        val_missingness:                Validation missingness object, if None, the missingness argument is used for the validation split.
        test_missingness:               Test missingness object, if None, the missingness argument is used for the test split.

        use_test_instead_val:           Loads test data instead of val data in "validation" loader.
        use_train_instead_test:         Loads train data instead of test data in "test" loader.
        use_train_and_test_for_train:   Concatenates train and test data for the training loader.
    """
    def __init__(self,
                 batch_size: int,

                 dataset: Dataset,
                 missingness: Dataset,

                 val_dataset: Optional[Dataset] = None, # In case you want to use different arguments in val
                 test_dataset: Optional[Dataset] = None, # In case you want to use different arguments in test
                 val_missingness: Optional[Dataset] = None, # In case you want to use different arguments in val
                 test_missingness: Optional[Dataset] = None, # In case you want to use different arguments in test

                 use_test_instead_val: bool = False,
                 use_train_instead_test: bool = False,
                 use_train_and_test_for_train: bool = False,

                 filter_fully_missing_train: bool = False,
                 filter_fully_missing_val: bool = False,
                 filter_fully_missing_test: bool = False,

                 num_first_datapoints_test: int = None,

                 setup_seed: int = None,
                 num_workers: int = None,
                ):
        super().__init__()
        self.save_hyperparameters()

        if self.hparams.use_train_and_test_for_train:
            assert self.hparams.filter_fully_missing_train == self.hparams.filter_fully_missing_test, \
                'Should filter fully missing data for both train and test.'

    def set_model(self, model):
        self.model = model

    def create_dataset(self, split: str, *, rng: torch.Generator = None):
        if split == 'train':
            dataset = copy.deepcopy(self.hparams.dataset)
        elif split == 'val':
            dataset =  copy.deepcopy(self.hparams.val_dataset
                                     if self.hparams.val_dataset is not None
                                     else self.hparams.dataset)
        elif split == 'test':
            dataset = copy.deepcopy(self.hparams.test_dataset
                                if self.hparams.test_dataset is not None
                                else self.hparams.dataset)
        else:
            raise NotImplementedError(f'{split=} is not implemented.')

        dataset.setup(split, rng=rng)
        return dataset

    def create_missingness(self, dataset: Dataset, split: str, *, ref_missingnessprovider=None, rng: torch.Generator):
        if split == 'train':
            missingness = copy.deepcopy(self.hparams.missingness)
        elif split == 'val':
            missingness = copy.deepcopy(self.hparams.val_missingness
                                        if self.hparams.val_missingness is not None
                                        else self.hparams.missingness)
        elif split == 'test':
            missingness = copy.deepcopy(self.hparams.test_missingness
                                        if self.hparams.test_missingness is not None
                                        else self.hparams.missingness)
        else:
            raise NotImplementedError(f'{split=} is not implemented.')

        missingness.setup(dataset, ref_missingnessprovider=ref_missingnessprovider, rng=rng)
        return missingness

    def create_and_setup_train_dataset(self, *, return_refs_to_orig_data_and_missingness: bool = False, ref_missingnessprovider=None):
        # More control by having different rngs for dataset and missingness
        rng_dataset = torch.Generator()
        rng_dataset.manual_seed(int(self.hparams.setup_seed*2.32/2))
        rng_missingness = torch.Generator()
        rng_missingness.manual_seed(int(self.hparams.setup_seed*2.47/2))

        # Training dataset
        train_data = self.create_dataset('train', rng=rng_dataset)
        orig_train_data = train_data

        # Initialise missingness
        train_data = self.create_missingness(train_data, 'train', ref_missingnessprovider=ref_missingnessprovider, rng=rng_missingness)
        train_missingnessprovider = train_data

        # Filter fully missing datapoints
        if self.hparams.filter_fully_missing_train:
            train_data = FullyMissingDataFilter(train_data, miss_mask_idx=train_data.miss_mask_idx)

        if return_refs_to_orig_data_and_missingness:
            return train_data, orig_train_data, train_missingnessprovider
        return train_data

    def create_and_setup_val_dataset(self, *, ref_missingnessprovider=None):
        # More control by having different rngs for dataset and missingness
        rng_dataset = torch.Generator()
        rng_dataset.manual_seed(int(self.hparams.setup_seed*3.32/2))
        rng_missingness = torch.Generator()
        rng_missingness.manual_seed(int(self.hparams.setup_seed*3.47/2))

        # Validation dataset
        val_data = self.create_dataset('val', rng=rng_dataset)

        # Initialise missingness
        val_data = self.create_missingness(val_data, 'val', ref_missingnessprovider=ref_missingnessprovider, rng=rng_missingness)

        # Filter fully missing datapoints
        if self.hparams.filter_fully_missing_val:
            val_data = FullyMissingDataFilter(val_data, miss_mask_idx=val_data.miss_mask_idx)

        return val_data

    def create_and_setup_test_dataset(self, *, ref_missingnessprovider=None):
        # More control by having different rngs for dataset and missingness
        rng_dataset = torch.Generator()
        rng_dataset.manual_seed(int(self.hparams.setup_seed*4.32/2))
        rng_missingness = torch.Generator()
        rng_missingness.manual_seed(int(self.hparams.setup_seed*4.47/2))

        # Test dataset
        test_data = self.create_dataset('test', rng=rng_dataset)

        # Initialise missingness
        test_data = self.create_missingness(test_data, 'test', ref_missingnessprovider=ref_missingnessprovider, rng=rng_missingness)

        # Filter fully missing datapoints
        if self.hparams.filter_fully_missing_test:
            test_data = FullyMissingDataFilter(test_data, miss_mask_idx=test_data.miss_mask_idx)

        return test_data

    def setup(self, stage: Optional[str] = None):
        if stage == 'fit':
            self.train_data, self.orig_train_data, self.train_missingnessprovider = \
                self.create_and_setup_train_dataset(return_refs_to_orig_data_and_missingness=True)
            if self.hparams.use_train_and_test_for_train:
                test_data = self.create_and_setup_test_dataset(ref_missingnessprovider=self.train_missingnessprovider)
                self.train_data = FastConcatDataset([self.train_data, test_data])

            # Augment datapoints with indices
            self.train_data = DatasetWithIndices(self.train_data)

            # Prepare validation data
            if self.hparams.use_test_instead_val:
                self.val_data = self.create_and_setup_test_dataset(ref_missingnessprovider=self.train_missingnessprovider)
            else:
                self.val_data = self.create_and_setup_val_dataset(ref_missingnessprovider=self.train_missingnessprovider)
            # Augment datapoints with indices
            self.val_data = DatasetWithIndices(self.val_data)

            print('Train data size:', len(self.train_data))
            print('Validation data size:', len(self.val_data))
        elif stage == 'test' and self.hparams.use_train_instead_test:
            # NOTE: not passing the ref_missingnessprovider to the test dataset, since that would offset the rng
            self.test_data = self.create_and_setup_train_dataset()

            # Augment datapoints with indices
            self.test_data = DatasetWithIndices(self.test_data)

            print('Test data size:', len(self.test_data))
        elif stage == 'test':
            self.test_data = self.create_and_setup_test_dataset(ref_missingnessprovider=self.train_missingnessprovider)

            # Augment datapoints with indices
            self.test_data = DatasetWithIndices(self.test_data)

            # Use only a subset of the datapoints
            if self.hparams.num_first_datapoints_test is not None:
                self.test_data = Subset(self.test_data, indices=torch.arange(0, min(len(self.test_data), self.hparams.num_first_datapoints_test)))

            print('Test data size:', len(self.test_data))
        else:
            raise NotImplementedError(f'{stage=} is not implemented.')

    def train_dataloader(self):
        # Because we're using batch-loading, we can use a single worker
        num_workers = 1 if self.hparams.num_workers is None else self.hparams.num_workers
        persistent_workers = num_workers > 0

        # Use a batch sampler, which queries a list of batch data indices,
        # which is faster than the standard sampler that queries one datapoint at a time.
        # With this batched-sampler only 1 worker will typically be enough.

        # Train data set is randomised and drops last incomplete batch
        sampler = RandomSampler(self.train_data)
        batch_sampler = BatchSampler(sampler, self.hparams.batch_size, drop_last=True)
        return DataLoader(self.train_data,
                          sampler=batch_sampler,
                          batch_size=None, # This is important to prevent pytorch unrolling the batch, which is slow
                          num_workers=num_workers,
                          pin_memory=True,
                          persistent_workers=persistent_workers,
        )

    def val_dataloader(self):
        # Because we're using batch-loading, we can use a single worker
        num_workers = 1 if self.hparams.num_workers is None else self.hparams.num_workers
        persistent_workers = num_workers > 0

        # Use a batch sampler, which queries a list of batch data indices,
        # which is faster than the standard sampler that queries one datapoint at a time.
        # With this batched-sampler only 1 worker will typically be enough.

        # Validation data set is not randomised and doesn't drop last incomplete batch
        sampler = SequentialSampler(self.val_data)
        batch_sampler = BatchSampler(sampler, self.hparams.batch_size, drop_last=False)
        return DataLoader(self.val_data,
                          sampler=batch_sampler,
                          batch_size=None, # This is important to prevent pytorch unrolling the batch, which is slow
                          num_workers=num_workers,
                          pin_memory=True,
                          persistent_workers=persistent_workers,
        )

    def test_dataloader(self):
        # Because we're using batch-loading, we can use a single worker
        num_workers = 1 if self.hparams.num_workers is None else self.hparams.num_workers
        persistent_workers = num_workers > 0

        # Test data set is not randomised and doesn't drop last incomplete batch
        sampler = SequentialSampler(self.test_data)
        batch_sampler = BatchSampler(sampler, self.hparams.batch_size, drop_last=False)
        return DataLoader(self.test_data,
                          sampler=batch_sampler,
                          batch_size=None, # This is important to prevent pytorch unrolling the batch, which is slow
                          num_workers=num_workers,
                          pin_memory=True,
                          persistent_workers=persistent_workers,
        )

class FastConcatDataset(Dataset):
    r"""Dataset as a concatenation of multiple datasets.

    This class is useful to assemble different existing datasets.

    This class unline the PyTorch ConcatDataset, works for batch-wise data loaders,
    which can be significantly cheaper.

    Args:
        datasets (sequence): List of datasets to be concatenated
    """

    datasets: List[Dataset]
    cumulative_sizes: List[int]

    def __init__(self, datasets: Iterable[Dataset]) -> None:
        super().__init__()
        self.datasets = list(datasets)
        assert len(self.datasets) > 0, 'datasets should not be an empty iterable'  # type: ignore[arg-type]
        assert len(self.datasets) == 2, 'Only two datasets are supported for now'  # type: ignore[arg-type]
        for d in self.datasets:
            assert not isinstance(d, IterableDataset), "FastConcatDataset does not support IterableDataset"
        self.size1 = len(self.datasets[0])
        self.size2 = len(self.datasets[1])

    def __len__(self) -> int:
        return self.size1 + self.size2

    def __getitems__(self, indices):
        return self.__getitem__(indices)

    def __getitem__(self, idx):
        squeeze_batch = False
        if isinstance(idx, int):
            idx = np.array([idx])
            squeeze_batch = True
        elif isinstance(idx, slice):
            idx = np.arange(idx.start or 0, idx.stop or len(self), idx.step or 1, dtype=np.int64)
        elif isinstance(idx, list):
            idx = np.array(idx)

        # Which dataset does the index belong to?
        idx1_mask = idx < self.size1
        idx2_mask = idx >= self.size1

        # Get data from the corresponding data sets
        data1 = self.datasets[0][(idx[idx1_mask]).tolist()]
        data2 = self.datasets[1][(idx[idx2_mask] - self.size1).tolist()]

        # Concatenate the two data matrices, making sure that the index order is correct
        unshuffle_idx = idx2_mask.argsort(kind='stable').argsort()
        return concat_and_unshuffle_datasets(data1, data2, unshuffle_idx, squeeze_batch)

def concat_and_unshuffle_datasets(data1, data2, unshuffle_idx: np.ndarray, squeeze_batch: bool):
    """
    Concatenates datasets and unshuffles the data according to the given indices.

    Args:
        data1: Data from dataset 1 to be concatenated
        data2: Data from dataset 2 to be concatenated
        unshuffle_idx: Indices to unshuffle the concatenated datasets
        squeeze_batch: Whether to squeeze the batch dimension (used when index is an int)
    """
    if isinstance(data1, torch.Tensor):
        data = torch.cat([data1, data2], dim=0)[unshuffle_idx]
        data = data.squeeze(0) if squeeze_batch else data
    elif isinstance(data1, np.ndarray):
        data = np.concatenate([data1, data2], axis=0)[unshuffle_idx]
        data = np.squeeze(data, axis=0) if squeeze_batch else data
    elif isinstance(data1, tuple):
        data = tuple(concat_and_unshuffle_datasets(d1, d2, unshuffle_idx, squeeze_batch) for d1, d2 in zip(data1, data2))
    elif isinstance(data1, list):
        data = [concat_and_unshuffle_datasets(d1, d2, unshuffle_idx, squeeze_batch) for d1, d2 in zip(data1, data2)]
    elif isinstance(data1, dict):
        data = {k: concat_and_unshuffle_datasets(v, data2[k], unshuffle_idx, squeeze_batch) for k, v in data1.items()}
    else:
        raise NotImplementedError(f'{type(data1)} is not implemented.')

    return data


class DummyMissingnessDataset(Dataset):
    """
    Dummy class that generates no missingness (useful when the original dataset has missingness already).

    Args:
        miss_mask_idx: Index of the missingness mask in the tuple.
    """
    def __init__(self, miss_mask_idx: int = 1):
        super().__init__()
        self.miss_mask_idx = miss_mask_idx

    def setup(self, dataset, *, ref_missingnessprovider: Dataset = None, rng: torch.Generator = None):
        self.dataset = dataset

    def __getitems__(self, idx):
        # This method enables using batched data loaders, which can be much faster then the standard data loader.
        return self.__getitem__(idx)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def __setitem__(self, key, value):
        self.dataset[key] = value

    def __len__(self):
        return len(self.dataset)


if __name__ == '__main__':
    # Some quick tests
    # Would be nice to refactor this into proper unit tests

    from imp_cfm.data.uci import UCIDataset
    from imp_cfm.data.uniform_missingness_provider import UniformMissingnessDataset
    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = UniformMissingnessDataset(total_miss=0.5),
                             filter_fully_missing_train = True,
                             setup_seed = 20240603,
                             num_workers = 8,
                            )

    data2 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = UniformMissingnessDataset(total_miss=0.5),
                             filter_fully_missing_train = True,
                             setup_seed = 20240603,
                             num_workers = 8,
                            )

    data.setup('fit')
    data.setup('test')
    data2.setup('fit')
    data2.setup('test')

    # Make sure that the data is the same with the same seed.
    for m1, m2 in zip(data.train_data[:], data2.train_data[:]):
        assert np.allclose(m1, m2), "Train data should be the same"
    for m1, m2 in zip(data.val_data[:], data2.val_data[:]):
        assert np.allclose(m1, m2), "Val data should be the same"
    for m1, m2 in zip(data.test_data[:], data2.test_data[:]):
        assert np.allclose(m1, m2), "Test data should be the same"

    data2 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = UniformMissingnessDataset(total_miss=0.5),
                             filter_fully_missing_train = True,
                             setup_seed = 20240604,
                             num_workers = 8,
                            )

    data2.setup('fit')
    data2.setup('test')

    # Make sure that the data is not the same with different seeds.
    assert not np.allclose(data.train_data[:][1], data2.train_data[:][1]), "Train masks should not be the same with different seeds"
    assert not np.allclose(data.val_data[:][1], data2.val_data[:][1]), "Val masks should not be the same with different seeds"
    assert not np.allclose(data.test_data[:][1], data2.test_data[:][1]), "Test masks should not be the same with different seeds"

    data3 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = UniformMissingnessDataset(total_miss=0.5),
                             filter_fully_missing_train = True,
                             use_train_instead_test = True,
                             setup_seed = 20240605,
                             num_workers = 8,
                            )

    data3.setup('fit')
    data3.setup('test')

    # Make sure that the train and test data are same when use_train_instead_test is True
    for m1, m2 in zip(data3.train_data[:], data3.test_data[:]):
        assert np.allclose(m1, m2), "Train and test data should be the same when use_train_instead_test is True"

    data3 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = UniformMissingnessDataset(total_miss=0.5),
                             filter_fully_missing_train = True,
                             use_test_instead_val = True,
                             setup_seed = 20240605,
                             num_workers = 8,
                            )

    data3.setup('fit')
    data3.setup('test')

    # Make sure that the val and test data are same when use_test_instead_val is True
    for m1, m2 in zip(data3.val_data[:], data3.test_data[:]):
        assert np.allclose(m1, m2), "Val and test data should be the same when use_test_instead_val is True"

    data3 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = UniformMissingnessDataset(total_miss=0.5),
                             filter_fully_missing_train = True,
                             filter_fully_missing_test = True,
                             use_train_and_test_for_train = True,
                             setup_seed = 20240605,
                             num_workers = 8,
                            )

    data3.setup('fit')
    data3.setup('test')

    # Make sure that the train data is the concatenation of train and test data when use_train_and_test_for_train is True
    # Last part of train data should be the same as test data
    for test_idx, train_idx in enumerate(range(len(data3.train_data)-len(data3.test_data), len(data3.train_data))):
        for m1, m2 in zip(data3.train_data[train_idx][:-1], data3.test_data[test_idx][:-1]): # Ignore data indices
            assert np.allclose(m1, m2), "Last part of train data should be the same as test data"

    #
    # Ampute
    #

    from imp_cfm.data.ampute_missingness_provider import AmputeMARLogisticMissingness

    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='banknote'),
                             missingness = AmputeMARLogisticMissingness(total_miss=0.3,
                                                                        p_obs=0.3,),
                             filter_fully_missing_train = True,
                             setup_seed = 20240601,
                             num_workers = 8,
                            )

    data.setup('fit')
    assert 0.25 < 1-np.mean(data.train_data[:][1]) < 0.35, "Missingness should be around 0.3"

    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='airfoil_self_noise'),
                             missingness = AmputeMARLogisticMissingness(total_miss=0.4,
                                                                        p_obs=0.3,),
                             filter_fully_missing_train = True,
                             setup_seed = 20240602,
                             num_workers = 8,
                            )

    data.setup('fit')
    assert 0.34 < 1-np.mean(data.train_data[:][1]) < 0.46, "Missingness should be around 0.4"

    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='california'),
                             missingness = AmputeMARLogisticMissingness(total_miss=0.5,
                                                                        p_obs=0.3,),
                             filter_fully_missing_train = True,
                             setup_seed = 20240603,
                             num_workers = 8,
                            )

    data.setup('fit')
    data.setup('test')
    assert 0.45 < 1-np.mean(data.train_data[:][1]) < 0.55, "Missingness should be around 0.5"

    data2 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='california'),
                             missingness = AmputeMARLogisticMissingness(total_miss=0.5,
                                                                        p_obs=0.3,),
                             filter_fully_missing_train = True,
                             setup_seed = 20240603,
                             num_workers = 8,
                            )

    data2.setup('fit')
    data2.setup('test')

    for m1, m2 in zip(data.train_data[:], data2.train_data[:]):
        assert np.allclose(m1, m2), "Train data should be the same"
    for m1, m2 in zip(data.val_data[:], data2.val_data[:]):
        assert np.allclose(m1, m2), "Val data should be the same"
    for m1, m2 in zip(data.test_data[:], data2.test_data[:]):
        assert np.allclose(m1, m2), "Test data should be the same"

    data3 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='libras'),
                             missingness = AmputeMARLogisticMissingness(total_miss=0.5,
                                                                        p_obs=0.3,),
                             filter_fully_missing_train = True,
                             setup_seed = 20240609,
                             num_workers = 8,
                            )

    data3.setup('fit')
    data3.setup('test')


    # Verify that the fully-observed dimensions are the same for all datasets
    train_fully_obs = data3.train_data[:][1].sum(0) == len(data3.train_data)
    val_fully_obs = data3.val_data[:][1].sum(0) == len(data3.val_data)
    test_fully_obs = data3.test_data[:][1].sum(0) == len(data3.test_data)
    assert np.allclose(train_fully_obs, val_fully_obs), "Fully-observed dimensions should be the same for train and val"
    assert np.allclose(train_fully_obs, test_fully_obs), "Fully-observed dimensions should be the same for train and test"
    # Also verify that the number of fully-observed dimensions is correct
    assert 0.28 < train_fully_obs.mean() < 0.32, "There should be about 0.3 fully-observed dimensions"

    # Verify that the missingness masks are not the same for train and val
    for m1, m2 in zip(data3.train_data[:len(data3.val_data)][1], data3.val_data[:][1]):
        assert not np.allclose(m1, m2), "Train and val masks should not be the same"
    for m1, m2 in zip(data3.train_data[:len(data3.test_data)][1], data3.test_data[:][1]):
        assert not np.allclose(m1, m2), "Train and val masks should not be the same"

    data3 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='parkinsons'),
                             missingness = AmputeMARLogisticMissingness(total_miss=0.5,
                                                                        p_obs=0.3,),
                             filter_fully_missing_train = True,
                             use_train_instead_test = True,
                             setup_seed = 20240605,
                             num_workers = 8,
                            )

    data3.setup('fit')
    data3.setup('test')

    # Make sure that the train and test data are same when use_train_instead_test is True
    for m1, m2 in zip(data3.train_data[:], data3.test_data[:]):
        assert np.allclose(m1, m2), "Train and test data should be the same when use_train_instead_test is True"


    from imp_cfm.data.ampute_missingness_provider import AmputeMNARLogisticMissingness

    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='banknote'),
                             missingness = AmputeMNARLogisticMissingness(mechanism='all',
                                                                         total_miss=0.3),
                             filter_fully_missing_train = True,
                             setup_seed = 20240601,
                             num_workers = 8,
                            )

    data.setup('fit')
    data.setup('test')
    assert 0.25 < 1-np.mean(data.train_data[:][1]) < 0.35, "Missingness should be around 0.3"

    data2 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='banknote'),
                             missingness = AmputeMNARLogisticMissingness(mechanism='all',
                                                                         total_miss=0.3),
                             filter_fully_missing_train = True,
                             setup_seed = 20240601,
                             num_workers = 8,
                            )

    data2.setup('fit')
    data2.setup('test')

    for m1, m2 in zip(data.train_data[:], data2.train_data[:]):
        assert np.allclose(m1, m2), "Train data should be the same"
    for m1, m2 in zip(data.val_data[:], data2.val_data[:]):
        assert np.allclose(m1, m2), "Val data should be the same"
    for m1, m2 in zip(data.test_data[:], data2.test_data[:]):
        assert np.allclose(m1, m2), "Test data should be the same"

    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='libras'),
                             missingness = AmputeMNARLogisticMissingness(mechanism='split',
                                                                         total_miss=0.3,
                                                                         p_obs=0.5),
                             filter_fully_missing_train = True,
                             setup_seed = 20240606,
                             num_workers = 8,
                            )

    data.setup('fit')
    data.setup('test')
    assert 0.25 < 1-np.mean(data.train_data[:][1]) < 0.35, "Missingness should be around 0.3"

    data2 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='libras'),
                             missingness = AmputeMNARLogisticMissingness(mechanism='split',
                                                                         total_miss=0.3,
                                                                         p_obs=0.5),
                             filter_fully_missing_train = True,
                             setup_seed = 20240606,
                             num_workers = 8,
                            )

    data2.setup('fit')
    data2.setup('test')

    for m1, m2 in zip(data.train_data[:], data2.train_data[:]):
        assert np.allclose(m1, m2), "Train data should be the same"
    for m1, m2 in zip(data.val_data[:], data2.val_data[:]):
        assert np.allclose(m1, m2), "Val data should be the same"
    for m1, m2 in zip(data.test_data[:], data2.test_data[:]):
        assert np.allclose(m1, m2), "Test data should be the same"

    from imp_cfm.data.ampute_missingness_provider import AmputeMNARSelfMaskingLogisticMissingness

    data = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='banknote'),
                             missingness = AmputeMNARSelfMaskingLogisticMissingness(total_miss=0.45),
                             filter_fully_missing_train = True,
                             setup_seed = 20240601,
                             num_workers = 8,
                            )

    data.setup('fit')
    data.setup('test')
    assert 0.40 < 1-np.mean(data.train_data[:][1]) < 0.50, "Missingness should be around 0.45"

    data2 = MissingDataModule(batch_size = 32,
                             dataset = UCIDataset(root='./data', dataset='banknote'),
                             missingness = AmputeMNARSelfMaskingLogisticMissingness(total_miss=0.45),
                             filter_fully_missing_train = True,
                             setup_seed = 20240601,
                             num_workers = 8,
                            )

    data2.setup('fit')
    data2.setup('test')

    for m1, m2 in zip(data.train_data[:], data2.train_data[:]):
        assert np.allclose(m1, m2), "Train data should be the same"
    for m1, m2 in zip(data.val_data[:], data2.val_data[:]):
        assert np.allclose(m1, m2), "Val data should be the same"
    for m1, m2 in zip(data.test_data[:], data2.test_data[:]):
        assert np.allclose(m1, m2), "Test data should be the same"

    from imp_cfm.data.fetch_uci import DATASETS as UCI_DATASETS
    for missingness in [0.25, 0.5, 0.75]:
        for seed in [20220118, 2022011811, 2022011822]:
            for dataset in sorted(UCI_DATASETS):
                datamodule = MissingDataModule(batch_size=32,
                                               dataset=UCIDataset(root='./data', dataset=dataset, return_targets=True),
                                               missingness=UniformMissingnessDataset(total_miss=missingness),
                                               filter_fully_missing_train=True,
                                               filter_fully_missing_val=True,
                                               filter_fully_missing_test=True,
                                               use_train_and_test_for_train=True,
                                               setup_seed=seed,
                                               num_workers=8)

                datamodule.setup('fit')
                # Get all the training data
                train_data = []
                for i in range(len(datamodule.train_data)):
                    train_data.append(datamodule.train_data[i])
                train_data = [np.stack(m) for m in tuple(zip(*train_data))]

                mask = train_data[1]

                assert not (~mask).all(axis=-1).any(), 'There should be no fully missing datapoints'

    print('All tests passed!')
