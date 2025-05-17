import os
import os.path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.utils.data as data
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import train_test_split

from einops import asnumpy


def create_and_save_dataset(dataset, num_samples=25000, seed=20240513):
    rng = torch.Generator()
    rng = rng.manual_seed(seed)

    # Generate dataset
    if dataset == 'ring':
        data = single_ring_sample(num_samples, rng=rng)
    elif dataset == 'mring':
        data = multi_rings_sample(num_samples, rng=rng)
    elif dataset == 'funnel':
        data = funnel_sample(num_samples, rng=rng)
        data = rotate_samples(data)
    elif dataset == 'banana':
        data = banana_sample(num_samples, rng=rng)
    elif dataset == 'cosine':
        data = cosine_sample(num_samples, rng=rng)
        data = rotate_samples(data)
    elif dataset == 'spiral':
        data = spiral_sample(num_samples, rng=rng)

    # Standardise data
    data = (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)

    # Split dataset
    num_valid_samples = int(len(data)*0.1)
    num_test_samples = int(len(data)*0.1)
    data_train, data_valtest = train_test_split(data, test_size=num_valid_samples + num_test_samples, shuffle=True, random_state=seed)
    data_val, data_test = train_test_split(data_valtest, test_size=num_test_samples, shuffle=False)

    if not os.path.exists(f'./data/synthetic/{dataset}'):
        os.makedirs(f'./data/synthetic/{dataset}')
    np.savez_compressed(f'./data/synthetic/{dataset}/train.npz', data=data_train)
    np.savez_compressed(f'./data/synthetic/{dataset}/val.npz', data=data_val)
    np.savez_compressed(f'./data/synthetic/{dataset}/test.npz', data=data_test)


class SyntheticDataset(data.Dataset):
    """
    A toy/synthetic dataset wrapper
    """

    def __init__(self,
                 root: str,
                 dataset: str):
        """
        Args:
            root:       root directory that contains all data
            dataset:    dataset name
        """
        super().__init__()

        self.data_dir = f'{root}/synthetic/{dataset}/'

    def setup(self, split, *, rng: torch.Generator = None):
        self.data = np.load(f'{self.data_dir}/{split}.npz')['data']
        self.data = self.data.astype(np.float32)

    def __getitems__(self, index):
        """
        This method enables using batched data loaders, which can be much faster then the standard data loader.
        Args:
            index: index of sample
        Returns:
            image: dataset sample
        """
        return self.__getitem__(index)

    def __getitem__(self, index):
        """
        Args:
            index: index of sample
        Returns:
            image: dataset sample
        """
        return self.data[index]

    def __setitem__(self, key, value):
        """
        Args:
            key: index of sample
        """
        self.data[key] = value

    def __len__(self):
        return self.data.shape[0]


# The below generation functions are adapted from https://github.com/april-tools/squared-npcs/blob/main/src/datasets/wrappers/artificial.py

def rotate_samples(data: np.ndarray, radia: float = np.pi * 0.25) -> np.ndarray:
    rot_data = data.copy()
    ox, oy = np.mean(data, axis=0)
    rot_data[:, 0] = ox + np.cos(radia) * (data[:, 0] - ox) - np.sin(radia) * (data[:, 1] - oy)
    rot_data[:, 1] = oy + np.sin(radia) * (data[:, 0] - ox) + np.cos(radia) * (data[:, 1] - oy)
    return rot_data


def rings_sample(num_samples: int, dim: int, sigma: float = 0.1, radia: Optional[list] = None, rng: torch.Generator = None):
    assert dim >= 2
    if radia is None:
        radia = [1, 3, 5]

    radia = np.asarray(radia)
    angles = asnumpy(torch.randn(num_samples, generator=rng)) * 2 * np.pi
    noise = asnumpy(torch.randn(num_samples, generator=rng)) * sigma

    weights = 2 * np.pi * radia
    weights /= np.sum(weights)

    radia_inds = asnumpy(torch.multinomial(torch.tensor(weights), num_samples, replacement=True, generator=rng))
    radius_samples = radia[radia_inds] + noise

    xs = radius_samples * np.sin(angles)
    ys = radius_samples * np.cos(angles)
    x = np.vstack((xs, ys)).T.reshape(num_samples, 2)

    result = np.zeros((num_samples, dim))
    result[:, :2] = x
    if dim > 2:
        result[:, 2:] = asnumpy(torch.randn(num_samples, dim-2, generator=rng)) * sigma
    return result


def single_ring_sample(num_samples: int, dim: int = 2, sigma: float = 0.26, rng: torch.Generator = None):
    return rings_sample(num_samples, dim, sigma, radia=[1], rng=rng)


def multi_rings_sample(num_samples: int, dim: int = 2, sigma: float = 0.2, rng: torch.Generator = None):
    return rings_sample(num_samples, dim, sigma, radia=[1, 3, 5], rng=rng)


def funnel_sample(num_samples: int, dim: int = 2, sigma: float = 2.0, rng: torch.Generator = None):
    def thresh(x: np.ndarray, low_lim: float = 0.0, high_lim: float = 5.0):
        return np.clip(np.exp(-x), low_lim, high_lim)
    data = asnumpy(torch.randn(num_samples, dim, generator=rng))
    data[:, 0] *= sigma
    v = thresh(data[:, 0:1])
    data[:, 1:] = data[:, 1:] * np.sqrt(v)
    return data


def banana_sample(num_samples: int, dim: int = 2, sigma: float = 2.0, cf: float = 0.2, rng: torch.Generator = None):
    data = asnumpy(torch.randn(num_samples, dim, generator=rng))
    data[:, 0] = sigma * data[:, 0]
    data[:, 1] = data[:, 1] + cf * (data[:, 0] ** 2 - sigma ** 2)
    if dim > 2:
        data[:, 2:] = asnumpy(torch.randn(num_samples, dim-2, generator=rng))
    return data


def cosine_sample(
        num_samples: int, dim: int = 2, sigma: float = 1.0,
        xlim: float = 4.0, omega: float = 2.0, alpha: float = 3.0, rng: torch.Generator = None
):
    x0 = asnumpy(torch.rand(num_samples, generator=rng)*xlim*2-xlim)
    x1 = alpha * np.cos(omega * x0)
    x = asnumpy(torch.randn(num_samples, dim, generator=rng))
    x[:, 0] = x0
    x[:, 1] *= sigma
    x[:, 1] += x1
    return x


def spiral_sample(
        num_samples: int, dim: int = 2, sigma: float = 0.5, eps: float = 1.0, r_scale: float = 1.5,
        length: float = np.pi, starts: Optional[list] = None, rng: torch.Generator = None):
    if starts is None:
        starts = [0.0, 2.0 / 3, 4.0 / 3]
    starts = length * np.asarray(starts)
    nstart = len(starts)

    data = np.zeros((num_samples + nstart, dim))
    batch_size = np.floor_divide(num_samples + nstart, nstart)

    def branch_params(a: np.ndarray, st: float):
        n = len(a)
        a = length * (a ** (1.0 / eps)) + st
        r = (a - st) * r_scale
        m = np.zeros((n, dim))
        v = np.ones((n, dim)) * sigma
        m[:, 0] = r * np.cos(a)
        m[:, 1] = r * np.sin(a)
        v[:, :2] = (a[:, None] - st) / length * sigma + 0.1
        return m, v

    def sample_branch(n: int, st: float):
        a = asnumpy(torch.rand(n, generator=rng))
        m, v = branch_params(a, st)
        out = m + asnumpy(torch.randn(n, dim, generator=rng)) * v
        return out

    for si, s in enumerate(starts):
        data[si * batch_size:(si + 1) * batch_size] = sample_branch(batch_size, s)
    return data[:num_samples]

def retrieve_default_dtype(numpy: bool = False) -> Union[torch.dtype, np.dtype]:
    dtype = torch.get_default_dtype()
    if not numpy:
        return dtype
    if dtype == torch.float32:
        return np.dtype(np.float32)
    if dtype == torch.float64:
        return np.dtype(np.float64)
    raise ValueError("Cannot map torch default dtype to np.dtype")

def get_data_range(data):
    data_min, data_max = np.min(data, axis=0), np.max(data, axis=0)
    drange = np.abs(data_max - data_min)
    data_min, data_max = (data_min - drange * 0.05), (data_max + drange * 0.05)
    xlim, ylim = [(data_min[i], data_max[i]) for i in range(len(data_min))]

    return xlim, ylim

def artificial_kde(data, bandwidth: float = 0.2, *, xlim = None, ylim = None) -> np.ndarray:
    # Get range of data
    xlim_temp, ylim_temp = get_data_range(data)
    if xlim is None:
        xlim = xlim_temp
    if ylim is None:
        ylim = ylim_temp

    def kde_samples_hmap(
            data: np.ndarray,
            xlim: Optional[Tuple[float, float]] = None,
            ylim: Optional[Tuple[float, float]] = None,
            zm: float = 0.0,
            nbins: int = 256,
            *,
            bandwidth: float = 0.2
    ) -> np.ndarray:
        if xlim is None:
            xlim = data[:, 0].min(), data[:, 0].max()
        if ylim is None:
            ylim = data[:, 1].min(), data[:, 1].max()

        zm_xamount = np.abs(xlim[1] - xlim[0])
        zm_yamount = np.abs(ylim[1] - ylim[0])
        xlim = (xlim[0] - zm * zm_xamount), (xlim[1] + zm * zm_xamount)
        ylim = (ylim[0] - zm * zm_yamount), (ylim[1] + zm * zm_yamount)

        xi, yi = np.mgrid[xlim[0]:xlim[1]:nbins * 1j, ylim[0]:ylim[1]:nbins * 1j]
        xy = np.stack([xi.flatten(), yi.flatten()], axis=1)\
            .astype(retrieve_default_dtype(numpy=True), copy=False)
        kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
        kde.fit(data)
        zi = np.exp(kde.score_samples(xy)).reshape(xi.shape)
        return zi

    kde = kde_samples_hmap(data, xlim=xlim, ylim=ylim, bandwidth=bandwidth)
    return kde, xlim, ylim

if __name__ == '__main__':
    # create_and_save_dataset('ring', 25000)
    # create_and_save_dataset('mring', 25000)
    # create_and_save_dataset('funnel', 25000)
    # create_and_save_dataset('banana', 25000)
    # create_and_save_dataset('cosine', 25000)
    # create_and_save_dataset('spiral', 25000)
    pass
