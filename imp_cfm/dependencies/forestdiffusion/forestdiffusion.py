import copy
import math
from functools import partial

import numpy as np

from ForestDiffusion import ForestDiffusionModel
from ForestDiffusion.utils.diffusion import VPSDE, get_pc_sampler

class ForestDiffusionModelNoClipping(ForestDiffusionModel):
    # Impute missing data by solving the reverse ODE while keeping the non-missing data intact
  def impute(self, k=1, X=None, label_y=None, repaint=False, r=5, j=0.1, n_t=None): # X is data with missing values
    assert self.diffusion_type != 'flow' # cannot use with flow=matching

    if X is None:
      X = self.X1
    if label_y is None:
      label_y = self.label_y
    if n_t is None:
      n_t = self.n_t

    if self.diffusion_type == 'vp':
      sde = VPSDE(beta_min=self.beta_min, beta_max=self.beta_max, N=n_t)

    if label_y is None: # single category 0
      mask_y = {}
      mask_y[0] = np.ones(X.shape[0], dtype=bool)
    else:
      mask_y = {} # mask for which observations has a specific value of y
      for i in range(len(self.y_uniques)):
        mask_y[self.y_uniques[i]] = np.zeros(X.shape[0], dtype=bool)
        mask_y[self.y_uniques[i]][label_y == self.y_uniques[i]] = True

    my_model_imputation = partial(self.my_model_imputation, X_miss=X, sde=sde, mask_y=mask_y, dmat=self.n_batch > 0)

    for i in range(k):
      y0 = np.random.normal(size=X.shape)

      mask_miss = np.isnan(X)
      y0_miss = y0[mask_miss].reshape(-1)
      solution = copy.deepcopy(X) # Solution start with dataset which contains some missing values
      if self.diffusion_type == 'vp':
        ode_solved = get_pc_sampler(my_model_imputation, sde=sde, denoise=True, repaint=repaint)(y0_miss, r=r, j=int(math.ceil(j*n_t)))
        solution[mask_miss] = ode_solved # replace missing values with imputed values
      solution = self.unscale(solution)
      solution = self.clean_onehot_data(solution)

       # NOTE: disable clipping since we don't use clipping for other methods.
    #   solution = self.clip_extremes(solution)

      # Concatenate y label if needed
      if self.label_y is not None:
        solution = np.concatenate((solution, np.expand_dims(label_y, axis=1)), axis=1)
      if i == 0:
        imputed_data = np.expand_dims(solution, axis=0)
      else:
        imputed_data = np.concatenate((imputed_data, np.expand_dims(solution, axis=0)), axis=0)
    return imputed_data[0] if k==1 else imputed_data
