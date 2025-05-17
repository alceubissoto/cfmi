"""
Adapted from: https://rmisstastic.netlify.app/how-to/python/generate_html/how%20to%20generate%20missing%20values
"""

from typing import List, Callable, Optional

import torch
import numpy as np
from scipy import optimize
from scipy.special import expit
from torch.utils.data import Dataset
from einops import reduce, asnumpy


def pick_coeffs(
    X: np.ndarray,
    idxs_obs: List[int] = [],
    idxs_nas: List[int] = [],
    self_mask: bool = False,
    *,
    rng = torch.random.Generator,
) -> np.ndarray:
    n, d = X.shape
    if self_mask:
        coeffs = torch.rand(d, generator=rng)
        coeffs = asnumpy(coeffs)
        Wx = X * coeffs
        coeffs /= np.std(Wx, 0)
    else:
        d_obs = len(idxs_obs)
        d_na = len(idxs_nas)
        coeffs = torch.rand((d_obs, d_na), generator=rng)
        coeffs = asnumpy(coeffs)
        Wx = X[:, idxs_obs] @ coeffs
        coeffs /= np.std(Wx, 0, keepdims=True)
    return coeffs


def fit_intercepts(
    X: np.ndarray, coeffs: np.ndarray, p: float, self_mask: bool = False
) -> np.ndarray:
    if self_mask:
        d = len(coeffs)
        intercepts = np.zeros(d)
        for j in range(d):

            def f(x: np.ndarray) -> np.ndarray:
                return expit(X * coeffs[j] + x).mean().item() - p

            intercepts[j] = optimize.bisect(f, -50, 50)
    else:
        d_obs, d_na = coeffs.shape
        intercepts = np.zeros(d_na)
        for j in range(d_na):

            def f(x: np.ndarray) -> np.ndarray:
                return expit(np.dot(X, coeffs[:, j]) + x).mean().item() - p

            intercepts[j] = optimize.bisect(f, -50, 50)
    return intercepts


def MAR_mask_logistic(
    X: np.ndarray,
    p: float,
    p_obs: float,
    sample_columns: bool = True,
    *,
    rng = torch.random.Generator,
) -> np.ndarray:
    """
    Missing at random mechanism with a logistic masking model. First, a subset of variables with *no* missing values is
    randomly selected. The remaining variables have missing values according to a logistic model with random weights,
    re-scaled so as to attain the desired proportion of missing values on those variables.

    Args:
        X : Data for which missing values will be simulated.
        p : Proportion of missing values to generate for variables which will have missing values.
        p_obs : Proportion of variables with *no* missing values that will be used for the logistic masking model.
        sample_columns: If True, the variables with no missing values are randomly selected. Otherwise, the first variables are selected.

    Kwargs:
        rng: Random number generator to use.

    Returns:
        mask : Mask of generated missing values (False if the value is missing).
        sample_mask: Function that generates the mask for a given input X.

    """

    d = X.shape[1]

    d_obs = max(
        int(p_obs * d), 1
    )  # number of variables that will have no missing values (at least one variable)
    d_na = d - d_obs  # number of variables that will have missing values

    # Sample variables that will all be observed, and those with missing values:
    if sample_columns:
        idxs_obs = torch.multinomial(torch.tensor([1.]*d), d_obs, replacement=False, generator=rng)
        idxs_obs = asnumpy(idxs_obs)
    else:
        idxs_obs = list(range(d_obs))

    idxs_nas = np.array([i for i in range(d) if i not in idxs_obs])

    # Other variables will have NA proportions that depend on those observed variables, through a logistic model
    # The parameters of this logistic model are random.

    # Pick coefficients so that W^Tx has unit variance (avoids shrinking)
    coeffs = pick_coeffs(X, idxs_obs, idxs_nas, rng=rng)
    # Pick the intercepts to have a desired amount of missing values
    intercepts = fit_intercepts(X[:, idxs_obs], coeffs, p)

    def sample_mask(X, *, rng):
        n = X.shape[0]
        mask = np.zeros((n, d)).astype(bool)
        ps = expit(X[:, idxs_obs] @ coeffs + intercepts)
        ber = torch.rand((n, d_na), generator=rng)
        ber = asnumpy(ber)
        mask[:, idxs_nas] = ber < ps
        return ~mask

    mask = sample_mask(X, rng=rng)
    return mask, sample_mask


def MNAR_mask_logistic(
    X: np.ndarray, p: float, p_params: float = 0.3, exclude_inputs: bool = True,
    *,
    rng = torch.random.Generator,
) -> np.ndarray:
    """
    Missing not at random mechanism with a logistic masking model. It implements two mechanisms:
    (i) Missing probabilities are selected with a logistic model, taking all variables as inputs. Hence, values that are
    inputs can also be missing.
    (ii) Variables are split into a set of inputs for a logistic model, and a set whose missing probabilities are
    determined by the logistic model. Then inputs are then masked MCAR (hence, missing values from the second set will
    depend on masked values.
    In either case, weights are random and the intercept is selected to attain the desired proportion of missing values.

    Args:
        X : Data for which missing values will be simulated.
        p : Proportion of missing values to generate for variables which will have missing values.
        p_params : Proportion of variables that will be used for the logistic masking model (only if exclude_inputs).
        exclude_inputs : True: mechanism (ii) is used, False: (i)

    Kwargs:
        rng: Random number generator to use.

    Returns:
        mask : Mask of generated missing values (False if the value is missing).
        sample_mask: Function that generates the mask for a given input X.

    """

    d = X.shape[1]

    d_params = (
        max(int(p_params * d), 1) if exclude_inputs else d
    )  # number of variables used as inputs (at least 1)
    d_na = (
        d - d_params if exclude_inputs else d
    )  # number of variables masked with the logistic model

    # Sample variables that will be parameters for the logistic regression:
    idxs_params = (
        asnumpy(torch.multinomial(torch.tensor([1.]*d), d_params, replacement=False, generator=rng))
        if exclude_inputs
        else np.arange(d)
    )
    idxs_nas = (
        np.array([i for i in range(d) if i not in idxs_params])
        if exclude_inputs
        else np.arange(d)
    )

    # Other variables will have NA proportions selected by a logistic model
    # The parameters of this logistic model are random.

    # Pick coefficients so that W^Tx has unit variance (avoids shrinking)
    coeffs = pick_coeffs(X, idxs_params, idxs_nas, rng=rng)
    # Pick the intercepts to have a desired amount of missing values
    intercepts = fit_intercepts(X[:, idxs_params], coeffs, p)

    def sample_mask(X, *, rng):
        n = X.shape[0]
        ps = expit(X[:, idxs_params] @ coeffs + intercepts)

        mask = np.zeros((n, d)).astype(bool)
        ber = torch.rand((n, d_na), generator=rng)
        ber = asnumpy(ber)
        mask[:, idxs_nas] = ber < ps

        # If the inputs of the logistic model are excluded from MNAR missingness,
        # mask some values used in the logistic model at random.
        # This makes the missingness of other variables potentially dependent on masked values

        if exclude_inputs:
            mask[:, idxs_params] = torch.rand((n, d_params), generator=rng) < p

        return ~mask

    mask = sample_mask(X, rng=rng)
    return mask, sample_mask


def MNAR_self_mask_logistic(X: np.ndarray, p: float,
    *,
    rng = torch.random.Generator,) -> np.ndarray:
    """
    Missing not at random mechanism with a logistic self-masking model. Variables have missing values probabilities
    given by a logistic model, taking the same variable as input (hence, missingness is independent from one variable
    to another). The intercepts are selected to attain the desired missing rate.

    Args:
        X : Data for which missing values will be simulated.
        p : Proportion of missing values to generate for variables which will have missing values.

    Kwargs:
        rng: Random number generator to use.

    Returns:
        mask : Mask of generated missing values (False if the value is missing).

    """

    d = X.shape[1]

    # Variables will have NA proportions that depend on those observed variables, through a logistic model
    # The parameters of this logistic model are random.

    # Pick coefficients so that W^Tx has unit variance (avoids shrinking)
    coeffs = pick_coeffs(X, self_mask=True, rng=rng)
    # Pick the intercepts to have a desired amount of missing values
    intercepts = fit_intercepts(X, coeffs, p, self_mask=True)

    def sample_mask(X, *, rng):
        n = X.shape[0]
        mask = np.zeros((n, d)).astype(bool)

        ps = expit(X * coeffs + intercepts)
        ber = torch.rand((n, d), generator=rng)
        ber = asnumpy(ber)

        mask = ber < ps
        return ~mask

    mask = sample_mask(X, rng=rng)
    return mask, sample_mask


def MNAR_mask_quantiles(
    X: np.ndarray,
    p: float,
    q: float,
    p_params: float,
    cut: str = "both",
    MCAR: bool = False,
    *,
    rng = torch.random.Generator,
) -> np.ndarray:
    """
    Missing not at random mechanism with quantile censorship. First, a subset of variables which will have missing
    variables is randomly selected. Then, missing values are generated on the q-quantiles at random. Since
    missingness depends on quantile information, it depends on masked values, hence this is a MNAR mechanism.

    Args:
        X : Data for which missing values will be simulated.
        p : Proportion of missing values to generate for variables which will have missing values.
        q : Quantile level at which the cuts should occur
        p_params : Proportion of variables that will have missing values
        cut : 'both', 'upper' or 'lower'. Where the cut should be applied. For instance, if q=0.25 and cut='upper', then missing values will be generated in the upper quartiles of selected variables.
        MCAR : If true, masks variables that were not selected for quantile censorship with a MCAR mechanism.

    Kwargs:
        rng: Random number generator to use.

    Returns:
        mask : Mask of generated missing values (False if the value is missing).

    """
    n, d = X.shape

    mask = np.zeros((n, d)).astype(bool)

    d_na = max(int(p_params * d), 1)  # number of variables that will have NMAR values

    # Sample variables that will have imps at the extremes
    idxs_na = asnumpy(torch.multinomial(torch.tensor([1.]*d), d_na, replacement=False, generator=rng))

    # check if values are greater/smaller that corresponding quantiles
    if cut == "upper":
        quants = np.quantile(X[:, idxs_na], 1 - q, dim=0)
        m = X[:, idxs_na] >= quants
    elif cut == "lower":
        quants = np.quantile(X[:, idxs_na], q, dim=0)
        m = X[:, idxs_na] <= quants
    elif cut == "both":
        u_quants = np.quantile(X[:, idxs_na], 1 - q, axis=0)
        l_quants = np.quantile(X[:, idxs_na], q, axis=0)
        m = (X[:, idxs_na] <= l_quants) | (X[:, idxs_na] >= u_quants)

    # Hide some values exceeding quantiles
    ber = asnumpy(torch.rand((n, d_na), generator=rng))
    mask[:, idxs_na] = (ber < p) & m

    if MCAR:
        # Add a mcar mecanism on top
        mask = mask | asnumpy(torch.rand((n, d), geneator=rng) < p)

    return ~mask

class AmputeMARLogisticMissingness(Dataset):
    """
    MAR missingness mechanism with a logistic masking model.

    Kwargs:
        total_miss:         Total fraction of values to be made missing.
        p_obs:              Proportion of variables with *no* missing values that will be used for the logistic masking model.
        sample_columns:     If True, the variables with no missing values are randomly selected. Otherwise, the first variables are selected.

        target_idx:         If the dataset returns tuples, then this should be the index
                            of the target data in the tuple for which the missing mask is added.
        dims_missing_idx:   Which dimensions should have missingness.
    """
    def __init__(self,
                 *,
                 total_miss: float = 0.00,
                 p_obs: float = 0.00,
                 sample_columns: bool = True,

                 target_idx: int = 0,
                 dims_missing_idx: List[int] = [-1,],
                 ):
        super().__init__()
        self.total_miss = total_miss
        self.p_miss = self.total_miss_to_p_miss(total_miss, p_obs)
        self.p_obs = p_obs
        self.sample_columns = sample_columns

        self.target_idx = target_idx
        self.miss_mask_idx = target_idx + 1
        self.dims_missing_idx = dims_missing_idx

    def total_miss_to_p_miss(self, total_miss, p_obs):
        # Convert total missinness to p_miss (proportion of missing values for variables which will have missing values)
        # total_miss = p_miss*(1-p_obs)
        return total_miss/(1-p_obs)

    def setup(self, dataset, *, ref_missingnessprovider: Dataset = None, rng: torch.Generator = None):
        self.dataset = dataset

        mask_generator = None
        if ref_missingnessprovider is not None:
            assert isinstance(ref_missingnessprovider, AmputeMARLogisticMissingness), 'ref_missingnessprovider should be an instance of AmputeMARLogisticMissingness'
            mask_generator = ref_missingnessprovider.mask_generator

        data = self._get_target_data()
        self.miss_mask = self.generate_missingness(data, mask_generator=mask_generator, rng=rng)

    def _get_target_data(self):
        data = self.dataset[:]
        if isinstance(data, tuple):
            # Get the data for which the missing masks are generated
            data = data[self.target_idx]

        # if isinstance(data, np.ndarray):
        #     data = torch.tensor(data)

        return data

    def generate_missingness(self, data, *, mask_generator: Optional[Callable], rng: torch.random.Generator):
        if mask_generator is None:
            mask, mask_generator = MAR_mask_logistic(data, self.p_miss, self.p_obs, sample_columns=self.sample_columns, rng=rng)
            self.mask_generator = mask_generator
        else:
            mask = mask_generator(data, rng=rng)
        return mask

    def __getitems__(self, indices: List[int]):
        # This method enables using batched data loaders, which can be much faster then the standard data loader.
        return self.__getitem__(indices)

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

    def __len__(self):
        return len(self.dataset)

class AmputeMNARLogisticMissingness(Dataset):
    """
    MNAR missingness mechanism with a logistic masking model.

    It implements two mechanisms:
    (i) Missing probabilities are selected with a logistic model, taking all variables as inputs. Hence, values that are
    inputs can also be missing.
    (ii) Variables are split into a set of inputs for a logistic model, and a set whose missing probabilities are
    determined by the logistic model. Then inputs are then masked MCAR (hence, missing values from the second set will
    depend on masked values.

    Kwargs:
        mechanism:          'all' or 'split'. If 'all', mechanism (i) is used. If 'split', mechanism (ii) is used.
        total_miss:         Total fraction of values to be made missing.
        p_obs:              Proportion of variables that will be used for the logistic masking model (only used in (ii) mechanism).

        target_idx:         If the dataset returns tuples, then this should be the index
                            of the target data in the tuple for which the missing mask is added.
        dims_missing_idx:   Which dimensions should have missingness.
    """
    def __init__(self,
                 *,
                 mechanism: str,
                 total_miss: float = 0.00,
                 p_obs: float = 0.00,

                 target_idx: int = 0,
                 dims_missing_idx: List[int] = [-1,],
                 ):
        super().__init__()
        self.mechanism = mechanism
        self.total_miss = total_miss
        self.p_obs = p_obs

        self.target_idx = target_idx
        self.miss_mask_idx = target_idx + 1
        self.dims_missing_idx = dims_missing_idx

    def setup(self, dataset, *, ref_missingnessprovider: Dataset = None, rng: torch.Generator = None):
        self.dataset = dataset

        mask_generator = None
        if ref_missingnessprovider is not None:
            assert isinstance(ref_missingnessprovider, AmputeMNARLogisticMissingness), 'ref_missingnessprovider should be an instance of AmputeMNARLogisticMissingness'
            mask_generator = ref_missingnessprovider.mask_generator

        data = self._get_target_data()
        self.miss_mask = self.generate_missingness(data, mask_generator=mask_generator, rng=rng)

    def _get_target_data(self):
        data = self.dataset[:]
        if isinstance(data, tuple):
            # Get the data for which the missing masks are generated
            data = data[self.target_idx]

        # if isinstance(data, np.ndarray):
        #     data = torch.tensor(data)

        return data

    def generate_missingness(self, data, *, mask_generator: Callable, rng: torch.random.Generator):
        if mask_generator is None:
            exclude_inputs = False if self.mechanism == 'all' else True
            mask, mask_generator = MNAR_mask_logistic(data, self.total_miss, self.p_obs, exclude_inputs=exclude_inputs, rng=rng)
            self.mask_generator = mask_generator
        else:
            mask = mask_generator(data, rng=rng)
        return mask

    def __getitems__(self, idx):
        # This method enables using batched data loaders, which can be much faster then the standard data loader.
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

    def __len__(self):
        return len(self.dataset)


class AmputeMNARSelfMaskingLogisticMissingness(Dataset):
    """
    MNAR missingness mechanism with a self-masking logistic masking model.

    Kwargs:
        total_miss:         Total fraction of values to be made missing.

        target_idx:         If the dataset returns tuples, then this should be the index
                            of the target data in the tuple for which the missing mask is added.
        dims_missing_idx:   Which dimensions should have missingness.
    """
    def __init__(self,
                 *,
                 total_miss: float = 0.00,

                 target_idx: int = 0,
                 dims_missing_idx: List[int] = [-1,],
                 ):
        super().__init__()
        self.total_miss = total_miss

        self.target_idx = target_idx
        self.miss_mask_idx = target_idx + 1
        self.dims_missing_idx = dims_missing_idx

    def setup(self, dataset, *, ref_missingnessprovider: Dataset = None, rng: torch.Generator = None):
        self.dataset = dataset

        mask_generator = None
        if ref_missingnessprovider is not None:
            assert isinstance(ref_missingnessprovider, AmputeMNARSelfMaskingLogisticMissingness), 'ref_missingnessprovider should be an instance of AmputeMNARSelfMaskingLogisticMissingness'
            mask_generator = ref_missingnessprovider.mask_generator

        data = self._get_target_data()
        self.miss_mask = self.generate_missingness(data, mask_generator=mask_generator, rng=rng)

    def _get_target_data(self):
        data = self.dataset[:]
        if isinstance(data, tuple):
            # Get the data for which the missing masks are generated
            data = data[self.target_idx]

        # if isinstance(data, np.ndarray):
        #     data = torch.tensor(data)

        return data

    def generate_missingness(self, data, *, mask_generator: Callable, rng: torch.random.Generator):
        if mask_generator is None:
            mask, mask_generator = MNAR_self_mask_logistic(data, self.total_miss, rng=rng)
            self.mask_generator = mask_generator
        else:
            mask = mask_generator(data, rng=rng)
        return mask

    def __getitems__(self, idx):
        # This method enables using batched data loaders, which can be much faster then the standard data loader.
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

    def __len__(self):
        return len(self.dataset)
