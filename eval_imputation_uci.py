import os.path
import shutil
from functools import partial
import time, datetime
from dateutil import relativedelta

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from einops import rearrange, repeat, asnumpy
from hyperimpute.plugins.imputers import Imputers as HyperImputers
from hyperimpute.plugins.imputers.plugin_gain import GainImputation
from hyperimpute.plugins.imputers.plugin_gain import enable_reproducible_results as gain_enable_reproducible_results

import pykeops


from lightning_fabric.utilities.seed import seed_everything, reset_seed
from pytorch_lightning.loggers.tensorboard import TensorBoardLogger

from eval_imputation_uci_argparser import build_argparser, construct_experiment_subdir
from imp_cfm.data.fetch_uci import TARGET_TYPES as UCI_TARGET_TYPES
from imp_cfm.utils.solver import FlowSolver, EulerWithArgs, MidpointWithArgs, DormandPrince45WithArgs, RungeKutta4WithArgs
from imp_cfm.models import ConditionalFlowMatching
from imp_cfm.models import CSDI

from imp_cfm.dependencies.otimputation.otimputer import OTimputer
from imp_cfm.dependencies.otimputation.softimpute import SoftImputeImputer
from imp_cfm.dependencies.otimputation.ice import IterativeImputerWithMetrics
from imp_cfm.dependencies.forestdiffusion.forestdiffusion import ForestDiffusionModelNoClipping

from imp_cfm.utils.imputation_metrics import (
    sinkhorn_autoblur,
    sinkhorn_per_imputation_autoblur,
    energymmd,
    energymmd_per_imputation,
    gaussianmmd_autoblur,
    gaussianmmd_per_imputation_autoblur,
    laplacianmmd_autoblur,
    laplacianmmd_per_imputation_autoblur,
    wasserstein1_1d,
    wasserstein1_1d_per_imputation,
    bures_correlations,
    bures_correlations_per_imputation,
    wasserstein2_multivariate,
    wasserstein2_multivariate_per_imputation,
    crps,
    rmse_per_imputation,
    mae_per_imputation,
    classifier_aucroc_per_imputation,
    regression_param_percentbias_avgwidth_coveragerate,
    regression_prediction_crps,
)


def impute(hparams, X_train, M_train, Y_true,
           cfm: ConditionalFlowMatching = None,
           csdi: CSDI = None,
           discrete_indices = None,
           targets_type = None,
           ):
    # Set missing values to nan
    X_train_nan = np.copy(X_train)
    X_train_nan[~M_train] = np.nan

    if hparams.imputer == 'mean':
        # Impute with empirical mean
        means = np.nanmean(X_train_nan, axis=0)
        X_train_imp = np.copy(X_train_nan)
        X_train_imp[~M_train] = repeat(means, 'd -> n d', n=X_train.shape[0])[~M_train]

        # n d -> n 1 d (only 1 imputation when using mean-impute)
        X_train_imp = X_train_imp[:, None, :]

    elif hparams.imputer == 'otimputer':

        X_train_imp = []
        for i in range(hparams.num_imputations):
            print(f'Imputation {i+1}/{hparams.num_imputations}')
            imputer = OTimputer(niter=3000)

            if hparams.cond_on_target:
                X_train_nan_Y = np.concatenate([X_train_nan, Y_true[:, None]], axis=-1)
                M_train_Y = np.concatenate([M_train, np.ones((M_train.shape[0], 1), dtype=bool)], axis=-1)
                X_train_imp_i, _ = imputer.fit_transform(X=X_train_nan_Y, mask=M_train_Y)
                X_train_imp_i = X_train_imp_i[..., :-1]
            else:
                X_train_imp_i, _ = imputer.fit_transform(X=X_train_nan, mask=M_train)

            X_train_imp.append(X_train_imp_i)

        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d')

    elif hparams.imputer == 'softimpute':

        X_train_imp = []
        for i in range(hparams.num_imputations):
            print(f'Imputation {i+1}/{hparams.num_imputations}')
            imputer = SoftImputeImputer(maxit=3000)

            if hparams.cond_on_target:
                X_train_nan_Y = np.concatenate([X_train_nan, Y_true[:, None]], axis=-1)
                M_train_Y = np.concatenate([M_train, np.ones((M_train.shape[0], 1), dtype=bool)], axis=-1)
                X_train_imp_i, _ = imputer.fit_transform(X=X_train_nan_Y, mask=M_train_Y)
                X_train_imp_i = X_train_imp_i[..., :-1]
            else:
                X_train_imp_i, _ = imputer.fit_transform(X=X_train_nan, mask=M_train)

            X_train_imp.append(X_train_imp_i)

        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d')

    elif hparams.imputer == 'mice':
        X_train_imp = []
        for i in range(hparams.num_imputations):
            X_train_nan_i = np.copy(X_train_nan)

            print(f'Imputation {i+1}/{hparams.num_imputations}')
            mice = IterativeImputerWithMetrics(random_state=hparams.seed_everything+i, max_iter=2000, sample_posterior=True, )
            if hparams.cond_on_target:
                X_train_nan_Y = np.concatenate([X_train_nan_i, Y_true[:, None]], axis=-1)
                X_train_imp_i, _ = mice.fit_transform(X_train_nan_Y)
                X_train_imp_i = X_train_imp_i[..., :-1]
            else:
                X_train_imp_i, _ = mice.fit_transform(X_train_nan_i)

            X_train_imp.append(X_train_imp_i)

        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d')

    elif hparams.imputer == 'missforest':
        X_train_imp = []
        for i in range(hparams.num_imputations):
            X_train_nan_i = np.copy(X_train_nan)

            print(f'Imputation {i+1}/{hparams.num_imputations}')
            missforest = IterativeImputerWithMetrics(RandomForestRegressor(), random_state=hparams.seed_everything+i, max_iter=200, verbose=False)
            if hparams.cond_on_target:
                X_train_nan_Y = np.concatenate([X_train_nan_i, Y_true[:, None]], axis=-1)
                X_train_imp_i, _ = missforest.fit_transform(X_train_nan_Y)
                X_train_imp_i = X_train_imp_i[..., :-1]
            else:
                X_train_imp_i, _ = missforest.fit_transform(X_train_nan_i)

            X_train_imp.append(X_train_imp_i)

        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d')

    elif hparams.imputer == 'hyperimpute':
        X_train_imp = []
        for i in range(hparams.num_imputations):
            X_train_nan_i = np.copy(X_train_nan)
            print(f'Imputation {i+1}/{hparams.num_imputations}')

            # Hyperimpute is _incredibly_ slow, so using 60 iterations, which is slightly greater than the default 40
            hyperimpute = HyperImputers().get('hyperimpute', n_inner_iter=60, random_state=hparams.seed_everything+i)
            if hparams.cond_on_target:
                X_train_nan_Y = np.concatenate([X_train_nan_i, Y_true[:, None]], axis=-1)
                X_train_imp_i = hyperimpute.fit_transform(X_train_nan_Y)
                X_train_imp_i = X_train_imp_i.to_numpy().astype(X_train_nan.dtype)
                X_train_imp_i = X_train_imp_i[..., :-1]
            else:
                X_train_imp_i = hyperimpute.fit_transform(X_train_nan_i)
                X_train_imp_i = X_train_imp_i.to_numpy().astype(X_train_nan.dtype)

            X_train_imp.append(X_train_imp_i)

        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d')

    elif hparams.imputer == 'gain':
        X_train_imp = []
        for i in range(hparams.num_imputations):
            X_train_nan_i = np.copy(X_train_nan)
            print(f'Imputation {i+1}/{hparams.num_imputations}')

            # The GAIN plugin in hyperimpute is not passing down the hyperparameters, so here's a quick workaround
            gain_enable_reproducible_results(hparams.seed_everything+i)
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            gain = GainImputation(n_epochs=25000) # NOTE: n_epochs means number of gradient steps, not epochs

            if hparams.cond_on_target:
                X_train_nan_Y = np.concatenate([X_train_nan_i, Y_true[:, None]], axis=-1)
                X_train_imp_i = gain.fit_transform(torch.tensor(X_train_nan_Y).to(DEVICE)).detach().cpu()
                X_train_imp_i = X_train_imp_i[..., :-1]
            else:
                X_train_imp_i = gain.fit_transform(torch.tensor(X_train_nan_i).to(DEVICE)).detach().cpu()

            X_train_imp.append(asnumpy(X_train_imp_i))

        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d')

    elif hparams.imputer == 'forestdiffusion_repaint':
        int_indexes = []
        bin_indexes = []
        cat_indexes = []
        if discrete_indices is not None:
            int_indexes = discrete_indices['int']
            bin_indexes = discrete_indices['bin']
            cat_indexes = discrete_indices['cat']

        if hparams.cond_on_target and (targets_type in (UCI_TARGET_TYPES.binary, UCI_TARGET_TYPES.categorical)):
            forest_model = ForestDiffusionModelNoClipping(X=X_train_nan,
                label_y=Y_true,
                n_t=51,
                model='xgboost', # in random_forest, xgboost, lgbm
                diffusion_type='vp', # vp, flow
                max_depth = 7, n_estimators = 100, # random_forest and xgboost hyperparameters
                eta=0.3, # xgboost hyperparameters
                num_leaves=31, # lgbm hyperparameters
                gpu_hist=False,
                duplicate_K=100,
                cat_indexes=cat_indexes,
                bin_indexes=bin_indexes,
                int_indexes=int_indexes,
                n_jobs=-1,
                n_batch=1,
                eps=1e-3, beta_min=0.1, beta_max=8,
                seed=hparams.seed_everything)
        elif hparams.cond_on_target:
            X_train_nan_Y = np.concatenate([X_train_nan, Y_true[:, None]], axis=-1)

            int_indexes_with_y = int_indexes
            cat_indexes_with_y = cat_indexes
            bin_indexes_with_y = bin_indexes
            if targets_type is UCI_TARGET_TYPES.integer:
                int_indexes_with_y = int_indexes_with_y + [X_train_nan.shape[1]]
            if targets_type is UCI_TARGET_TYPES.categorical:
                cat_indexes_with_y = cat_indexes_with_y + [X_train_nan.shape[1]]
            if targets_type is UCI_TARGET_TYPES.binary:
                bin_indexes_with_y = bin_indexes_with_y + [X_train_nan.shape[1]]

            forest_model = ForestDiffusionModelNoClipping(X=X_train_nan_Y,
                n_t=51,
                model='xgboost', # in random_forest, xgboost, lgbm
                diffusion_type='vp', # vp, flow
                max_depth = 7, n_estimators = 100, # random_forest and xgboost hyperparameters
                eta=0.3, # xgboost hyperparameters
                num_leaves=31, # lgbm hyperparameters
                gpu_hist=False,
                duplicate_K=100,
                cat_indexes=cat_indexes_with_y,
                bin_indexes=bin_indexes_with_y,
                int_indexes=int_indexes_with_y,
                n_jobs=-1,
                n_batch=1,
                eps=1e-3, beta_min=0.1, beta_max=8,
                seed=hparams.seed_everything)
        else:
            forest_model = ForestDiffusionModelNoClipping(X=X_train_nan,
                n_t=51,
                model='xgboost', # in random_forest, xgboost, lgbm
                diffusion_type='vp', # vp, flow
                max_depth = 7, n_estimators = 100, # random_forest and xgboost hyperparameters
                eta=0.3, # xgboost hyperparameters
                num_leaves=31, # lgbm hyperparameters
                gpu_hist=False,
                duplicate_K=100,
                cat_indexes=cat_indexes,
                bin_indexes=bin_indexes,
                int_indexes=int_indexes,
                n_jobs=-1,
                n_batch=1,
                eps=1e-3, beta_min=0.1, beta_max=8,
                seed=hparams.seed_everything)

        assert forest_model.diffusion_type == 'vp'
        X_train_imp = forest_model.impute(repaint=True, r=10, j=0.1, k=hparams.num_imputations, n_t=51)
        if hparams.cond_on_target:
            X_train_imp = X_train_imp[..., :-1]
        X_train_imp = rearrange(X_train_imp, 'k b d -> b k d').astype(np.float32)

    elif hparams.imputer == 'csdi':
        # Replace missing values with zeros
        X_train_zeros = X_train_nan
        X_train_zeros[~M_train] = 0.

        assert hparams.cond_on_target == csdi.hparams.cond_on_target, 'CSDI model was trained with different cond_on_target setting.'

        with torch.inference_mode():
            X_train_imp = csdi.sample_imputations(torch.tensor(X_train_zeros), torch.tensor(M_train), torch.tensor(Y_true),
                                                  num_imps=hparams.num_imputations,)
    elif hparams.imputer == 'cfm_euler':
        # Replace missing values with zeros
        X_train_zeros = X_train_nan
        X_train_zeros[~M_train] = 0.

        assert hparams.cond_on_target == cfm.hparams.cond_on_target, 'CFM model was trained with different cond_on_target setting.'

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=EulerWithArgs(), atol=1e-5, rtol=1e-5,)
            X_train_imp = cfm.sample_imputations(torch.tensor(X_train_zeros), torch.tensor(M_train), torch.tensor(Y_true),
                                                 num_t=101,
                                                 num_imps=hparams.num_imputations,
                                                 solver=solver)
    elif hparams.imputer == 'cfm_midpoint':
        # Replace missing values with zeros
        X_train_zeros = X_train_nan
        X_train_zeros[~M_train] = 0.

        assert hparams.cond_on_target == cfm.hparams.cond_on_target, 'CFM model was trained with different cond_on_target setting.'

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=MidpointWithArgs(), atol=1e-5, rtol=1e-5,)
            X_train_imp = cfm.sample_imputations(torch.tensor(X_train_zeros), torch.tensor(M_train), torch.tensor(Y_true),
                                                 num_t=101,
                                                 num_imps=hparams.num_imputations,
                                                 solver=solver)
    elif hparams.imputer == 'cfm_dopri5':
        # Replace missing values with zeros
        X_train_zeros = X_train_nan
        X_train_zeros[~M_train] = 0.

        assert hparams.cond_on_target == cfm.hparams.cond_on_target, 'CFM model was trained with different cond_on_target setting.'

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=DormandPrince45WithArgs(), atol=1e-5, rtol=1e-5,)
            X_train_imp = cfm.sample_imputations(torch.tensor(X_train_zeros), torch.tensor(M_train), torch.tensor(Y_true),
                                                 num_t=101,
                                                 num_imps=hparams.num_imputations,
                                                 solver=solver)
    elif hparams.imputer == 'cfm_rk4':
        # Replace missing values with zeros
        X_train_zeros = X_train_nan
        X_train_zeros[~M_train] = 0.

        assert hparams.cond_on_target == cfm.hparams.cond_on_target, 'CFM model was trained with different cond_on_target setting.'

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=RungeKutta4WithArgs(), atol=1e-5, rtol=1e-5,)
            X_train_imp = cfm.sample_imputations(torch.tensor(X_train_zeros), torch.tensor(M_train), torch.tensor(Y_true),
                                                 num_t=101,
                                                 num_imps=hparams.num_imputations,
                                                 solver=solver)
    else:
        raise NotImplementedError(f'Imputer {hparams.imputer} not implemented!')

    X_train_imp = asnumpy(X_train_imp)

    return X_train_imp

def compute_imputation_metric(X_true, M, X_imps, *, metric_name, hparams, Y_true=None, targets_type=None):
    if metric_name == 'sinkhorn':
        metric_value = sinkhorn_autoblur(X_imps, X_true,
                                         backend=hparams.geomloss_backend, scaling=0.9)
    elif metric_name == 'sinkhorn_per_imputation':
        metric_value = sinkhorn_per_imputation_autoblur(X_imps, X_true,
                                                        backend=hparams.geomloss_backend, scaling=0.9, batch_size=hparams.geomloss_batch_size)
    elif metric_name == 'energymmd':
        metric_value = energymmd(X_imps, X_true,
                                 backend=hparams.geomloss_backend)
    elif metric_name == 'energymmd_per_imputation':
        metric_value = energymmd_per_imputation(X_imps, X_true,
                                                backend=hparams.geomloss_backend, batch_size=hparams.geomloss_batch_size)
    elif metric_name == 'gaussianmmd':
        metric_value = gaussianmmd_autoblur(X_imps, X_true,
                                            backend=hparams.geomloss_backend)
    elif metric_name == 'gaussianmmd_per_imputation':
        metric_value = gaussianmmd_per_imputation_autoblur(X_imps, X_true,
                                                           backend=hparams.geomloss_backend, batch_size=hparams.geomloss_batch_size)
    elif metric_name == 'laplacianmmd':
        metric_value = laplacianmmd_autoblur(X_imps, X_true,
                                             backend=hparams.geomloss_backend)
    elif metric_name == 'laplacianmmd_per_imputation':
        metric_value = laplacianmmd_per_imputation_autoblur(X_imps, X_true,
                                                            backend=hparams.geomloss_backend, batch_size=hparams.geomloss_batch_size)
    elif metric_name == 'wasserstein1_1d':
        metric_value = wasserstein1_1d(X_imps, X_true,)
    elif metric_name == 'wasserstein1_1d_per_imputation':
        metric_value = wasserstein1_1d_per_imputation(X_imps, X_true,)
    elif metric_name == 'bures_correlations':
        metric_value = bures_correlations(X_imps, X_true,)
    elif metric_name == 'bures_correlations_per_imputation':
        metric_value = bures_correlations_per_imputation(X_imps, X_true,)
    elif metric_name == 'wasserstein2_multivariate':
        metric_value = wasserstein2_multivariate(X_imps, X_true, M)
    elif metric_name == 'wasserstein2_multivariate_per_imputation':
        metric_value = wasserstein2_multivariate_per_imputation(X_imps, X_true, M)
    elif metric_name == 'crps':
        metric_value = crps(X_imps, X_true, M)
    elif metric_name == 'rmse_per_imputation':
        metric_value = rmse_per_imputation(X_imps, X_true, M)
    elif metric_name == 'mae_per_imputation':
        metric_value = mae_per_imputation(X_imps, X_true, M)
    elif metric_name == 'classifier_aucroc_per_imputation':
        num_classes = 0
        if targets_type is UCI_TARGET_TYPES.binary:
            num_classes = 2
        elif targets_type in (UCI_TARGET_TYPES.categorical, UCI_TARGET_TYPES.integer):
            num_classes = len(np.unique(Y_true))
        metric_value = classifier_aucroc_per_imputation(X_imps, X_true, Y_true, num_classes=num_classes)
    elif metric_name == 'regression_param_percentbias_avgwidth_coveragerate':
        num_classes = 0  # For continuous and integer (ordered) variables use linear regression
        if targets_type in (UCI_TARGET_TYPES.binary, UCI_TARGET_TYPES.categorical):
            # NOTE: Might be unstable for binary and categorical targets due to quasi-separation,
            # so the results may not be reliable for num_classes >= 2
            # num_classes = 2 if targets_type is UCI_TARGET_TYPES.binary else len(np.unique(Y_true))
            # NOTE: too unstable with binary and categorical targets, so skipping.
            metric_value = np.array([[np.nan], [np.nan], [np.nan]])
        else:
            percent_bias, avg_width, cov_rate = regression_param_percentbias_avgwidth_coveragerate(X_imps, X_true, Y_true, num_classes=num_classes)
            # Stacking the metrics into a single array
            metric_value = np.stack([percent_bias, avg_width, cov_rate], axis=0)
    elif metric_name == 'regression_prediction_crps':
        num_classes = 0 # For continuous and integer (ordered) variables use linear regression
        if targets_type is UCI_TARGET_TYPES.binary:
            num_classes = 2
        elif targets_type is UCI_TARGET_TYPES.categorical:
            num_classes = len(np.unique(Y_true))
        metric_value = regression_prediction_crps(X_imps, X_true, Y_true, num_classes=num_classes)
    else:
        raise ValueError(f'Metric {metric_name} is not implemented!')

    return metric_value

def run(hparams):
    # Set random seed
    # NOTE: this must be done before any class initialisation,
    # hence also before the call to parser.instantiate_classes()
    seed_everything(hparams.seed_everything, workers=True)

    # Construct the experiment directory
    experiment_subdir = construct_experiment_subdir(hparams)
    if hparams.default_root_dir is None:
        experiment_dir = f'./{experiment_subdir}'
        pykeops_cache_dir = None
    else:
        experiment_dir = f'{hparams.default_root_dir}/{experiment_subdir}'
        # Running on cluster. Use per-experiment pykeops caches to avoid concurrency issues.
        pykeops_cache_dir = f'{hparams.default_root_dir}/pykeops_cache/{experiment_subdir}'
        pykeops.set_build_folder(pykeops_cache_dir)
        pykeops.clean_pykeops()

    # Load CFM model
    cfm_model = None
    if hparams.cfm_model_path is not None:
        model_path = hparams.cfm_model_path.format(hparams.seed_everything, hparams.data.setup_seed, '{}')

        versions = sorted(list(int(f.split('_')[1]) for f in os.listdir(model_path.split('version_')[0])))
        if len(versions) > 1:
            print('More than one version is available:', versions, '. Loading ', versions[-1])
        version = versions[-1]
        model_path = model_path.format(version)

        if os.path.isdir(model_path):
            models = os.listdir(model_path)
            if hparams.cfm_load_best is not None and hparams.cfm_load_best:
                models.remove('last.ckpt')
            if len(models) > 1:
                raise ValueError(f'Too many models in path: {model_path}')
            model_path = os.path.join(model_path, models[0])

        print('CFM model path:', model_path)

        cfm_model = ConditionalFlowMatching.load_from_checkpoint(checkpoint_path=model_path)
        cfm_model = cfm_model.eval()

    # Load CSDI model
    csdi_model = None
    if hparams.csdi_model_path is not None:
        model_path = hparams.csdi_model_path.format(hparams.seed_everything, hparams.data.setup_seed, '{}')

        versions = sorted(list(int(f.split('_')[1]) for f in os.listdir(model_path.split('version_')[0])))
        if len(versions) > 1:
            print('More than one version is available:', versions, '. Loading ', versions[-1])
        version = versions[-1]
        model_path = model_path.format(version)

        if os.path.isdir(model_path):
            models = os.listdir(model_path)
            if hparams.csdi_load_best is not None and hparams.csdi_load_best:
                models.remove('last.ckpt')
            if len(models) > 1:
                raise ValueError(f'Too many models in path: {model_path}')
            model_path = os.path.join(model_path, models[0])

        print('CSDI model path:', model_path)

        csdi_model = CSDI.load_from_checkpoint(checkpoint_path=model_path)
        csdi_model = csdi_model.eval()

    assert not (cfm_model is not None and csdi_model is not None), 'Either CFM or CSDI model must be provided, not both.'

    # The instantiation steps might be different for different models.
    # Hence we reset the seed before training such that the seed at the start of lightning setup is the same.
    reset_seed()

    # Instantiate the data module
    # datamodule = MissingDataModule(**hparams.data)
    hparams = parser.instantiate_classes(hparams)
    datamodule = hparams.data

    # Begin imputing and evaluating
    datamodule.setup('fit')
    # Get all the training data
    # train_data = []
    # for i in range(len(datamodule.train_data)):
    #     train_data.append(datamodule.train_data[i])
    # train_data = [np.stack(m) for m in tuple(zip(*train_data))]
    train_data = datamodule.train_data[:]

    # Get details of the data
    X_train, M_train, I_train = train_data[0], train_data[1], train_data[-1]
    if isinstance(X_train, torch.Tensor):
        X_train = asnumpy(X_train)
    if isinstance(M_train, torch.Tensor):
        M_train = asnumpy(M_train)
    int_x_idxs = datamodule.orig_train_data.int_x_idxs
    bin_x_idxs = datamodule.orig_train_data.bin_x_idxs
    cat_x_idxs = datamodule.orig_train_data.cat_x_idxs
    discrete_indices = {
        'int': int_x_idxs,
        'bin': bin_x_idxs,
        'cat': cat_x_idxs
    }

    # Target variable information
    assert datamodule.orig_train_data.return_targets, 'Targets must be returned for evaluation.'

    targets_type = datamodule.orig_train_data.targets_type
    Y_true = train_data[2]
    if isinstance(Y_true, torch.Tensor):
        Y_true = asnumpy(Y_true)

    # The instantiation steps might be different for different models.
    # Hence we reset the seed before training such that the seed at the start of lightning setup is the same.
    reset_seed()

    logger = TensorBoardLogger(experiment_dir)

    # Impute the data
    start_imp = datetime.datetime.fromtimestamp(time.time())
    X_train_imp = impute(hparams, X_train, M_train, Y_true,
                         cfm=cfm_model, csdi=csdi_model,
                         discrete_indices=discrete_indices,
                         targets_type=targets_type,)
    end_imp = datetime.datetime.fromtimestamp(time.time())
    total_time = relativedelta.relativedelta(end_imp, start_imp)
    print('Finished imputation in', "%d days, %d hours, %d minutes and %d seconds"
          % (total_time.days, total_time.hours, total_time.minutes, total_time.seconds))
    time_delta = (end_imp - start_imp)
    logger.log_metrics({"imputation_time_seconds": time_delta.seconds, "imputation_time_microseconds": time_delta.microseconds})

    # Eval imputations
    for i, metric in enumerate(hparams.metrics):
        print('Evaluating:', metric)
        X_train_imp_copy = X_train_imp.copy()
        X_train_copy = X_train.copy()

        # Print duration
        start = datetime.datetime.fromtimestamp(time.time())
        loss = compute_imputation_metric(X_train_copy, M_train, X_train_imp_copy,
                                         metric_name=metric, hparams=hparams,
                                         Y_true=Y_true, targets_type=targets_type)
        end = datetime.datetime.fromtimestamp(time.time())
        total_time = relativedelta.relativedelta(end, start)
        print('Finished in', "%d days, %d hours, %d minutes and %d seconds" % (total_time.days, total_time.hours, total_time.minutes, total_time.seconds))

        logger.finalize('success')

        print('Avg loss:', np.mean(loss))
        if isinstance(loss, np.ndarray) and loss.size != 1:
            print('Avg loss stderr:', np.std(loss, ddof=0)/ (len(loss)**0.5))
        print()

        # Save scores
        if not os.path.exists(experiment_dir):
            os.makedirs(experiment_dir)
        np.savez(os.path.join(experiment_dir, f'{metric}.npz'),
                 loss=loss)

    # Delete per-experiment pykeops cache
    if pykeops_cache_dir is not None:
        print('Removing pykeops cache:', pykeops_cache_dir)
        shutil.rmtree(pykeops_cache_dir)

if __name__ == '__main__':
    parser = build_argparser()

    # Parse arguments
    hparams = parser.parse_args()

    run(hparams)
