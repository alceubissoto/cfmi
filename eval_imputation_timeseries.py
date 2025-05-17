import os.path
import math
import time, datetime
from functools import partial
from dateutil import relativedelta

import numpy as np
import torch
from einops import asnumpy
from tqdm import trange

from lightning_fabric.utilities.seed import seed_everything, reset_seed
from pytorch_lightning.loggers.tensorboard import TensorBoardLogger

from eval_imputation_timeseries_argparser import build_argparser, construct_experiment_subdir
from imp_cfm.utils.solver import FlowSolver, EulerWithArgs, MidpointWithArgs, DormandPrince45WithArgs, RungeKutta4WithArgs
from imp_cfm.models import ConditionalFlowMatching
from imp_cfm.models import CSDI

from imp_cfm.utils.imputation_metrics import (
    crps,
    normalised_crps,
    rmse,
    mae
)


def impute(hparams, X_test, M_test,
           cfm: ConditionalFlowMatching = None,
           csdi: CSDI = None,
           ):
    # Set missing values to nan
    X_test_nan = np.copy(X_test)
    X_test_nan[~M_test] = np.nan

    if hparams.imputer == 'csdi':
        # Replace missing values with zeros
        X_test_zeros = X_test_nan
        X_test_zeros[~M_test] = 0.

        with torch.inference_mode():
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            csdi = csdi.to(DEVICE)
            batch_size=4
            X_test_imp = []
            for batch_idx in trange(math.ceil(X_test_zeros.shape[0]/batch_size)):
                X_test_zeros_i = X_test_zeros[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_test_zeros.shape[0])]
                M_test_i = M_test[batch_size*batch_idx:min(batch_size*(batch_idx+1), M_test.shape[0])]
                X_test_imp_i = csdi.sample_imputations(torch.tensor(X_test_zeros_i, device=DEVICE), torch.tensor(M_test_i, device=DEVICE), None,
                                                      num_imps=hparams.num_imputations,).detach().cpu()
                X_test_imp.append(X_test_imp_i)

            X_test_imp = torch.cat(X_test_imp, dim=0)
    elif hparams.imputer == 'cfm_euler':
        # Replace missing values with zeros
        X_test_zeros = X_test_nan
        X_test_zeros[~M_test] = 0.

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=EulerWithArgs(), atol=1e-5, rtol=1e-5,)
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cfm = cfm.to(DEVICE)
            batch_size=4
            X_test_imp = []
            for batch_idx in trange(math.ceil(X_test_zeros.shape[0]/batch_size)):
                X_test_zeros_i = X_test_zeros[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_test_zeros.shape[0])]
                M_test_i = M_test[batch_size*batch_idx:min(batch_size*(batch_idx+1), M_test.shape[0])]
                X_test_imp_i = cfm.sample_imputations(torch.tensor(X_test_zeros_i, device=DEVICE), torch.tensor(M_test_i, device=DEVICE), None,
                                                    num_t=101,
                                                    num_imps=hparams.num_imputations,
                                                    solver=solver).detach().cpu()
                X_test_imp.append(X_test_imp_i)

            X_test_imp = torch.cat(X_test_imp, dim=0)
    elif hparams.imputer == 'cfm_midpoint':
        # Replace missing values with zeros
        X_test_zeros = X_test_nan
        X_test_zeros[~M_test] = 0.

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=MidpointWithArgs(), atol=1e-5, rtol=1e-5,)
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cfm = cfm.to(DEVICE)
            batch_size=4
            X_test_imp = []
            for batch_idx in trange(math.ceil(X_test_zeros.shape[0]/batch_size)):
                X_test_zeros_i = X_test_zeros[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_test_zeros.shape[0])]
                M_test_i = M_test[batch_size*batch_idx:min(batch_size*(batch_idx+1), M_test.shape[0])]
                X_test_imp_i = cfm.sample_imputations(torch.tensor(X_test_zeros_i, device=DEVICE), torch.tensor(M_test_i, device=DEVICE), None,
                                                    num_t=101,
                                                    num_imps=hparams.num_imputations,
                                                    solver=solver).detach().cpu()
                X_test_imp.append(X_test_imp_i)

            X_test_imp = torch.cat(X_test_imp, dim=0)
    elif hparams.imputer == 'cfm_dopri5':
        # Replace missing values with zeros
        X_test_zeros = X_test_nan
        X_test_zeros[~M_test] = 0.

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=DormandPrince45WithArgs(), atol=1e-5, rtol=1e-5,)
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cfm = cfm.to(DEVICE)
            batch_size=4
            X_test_imp = []
            for batch_idx in trange(math.ceil(X_test_zeros.shape[0]/batch_size)):
                X_test_zeros_i = X_test_zeros[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_test_zeros.shape[0])]
                M_test_i = M_test[batch_size*batch_idx:min(batch_size*(batch_idx+1), M_test.shape[0])]
                X_test_imp_i = cfm.sample_imputations(torch.tensor(X_test_zeros_i, device=DEVICE), torch.tensor(M_test_i, device=DEVICE), None,
                                                    num_t=101,
                                                    num_imps=hparams.num_imputations,
                                                    solver=solver).detach().cpu()
                X_test_imp.append(X_test_imp_i)

            X_test_imp = torch.cat(X_test_imp, dim=0)
    elif hparams.imputer == 'cfm_rk4':
        # Replace missing values with zeros
        X_test_zeros = X_test_nan
        X_test_zeros[~M_test] = 0.

        with torch.inference_mode():
            solver = partial(FlowSolver, ode_solver=RungeKutta4WithArgs(), atol=1e-5, rtol=1e-5,)
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cfm = cfm.to(DEVICE)
            batch_size=4
            X_test_imp = []
            for batch_idx in trange(math.ceil(X_test_zeros.shape[0]/batch_size)):
                X_test_zeros_i = X_test_zeros[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_test_zeros.shape[0])]
                M_test_i = M_test[batch_size*batch_idx:min(batch_size*(batch_idx+1), M_test.shape[0])]
                X_test_imp_i = cfm.sample_imputations(torch.tensor(X_test_zeros_i, device=DEVICE), torch.tensor(M_test_i, device=DEVICE), None,
                                                    num_t=101,
                                                    num_imps=hparams.num_imputations,
                                                    solver=solver).detach().cpu()
                X_test_imp.append(X_test_imp_i)

            X_test_imp = torch.cat(X_test_imp, dim=0)
    else:
        raise NotImplementedError(f'Imputer {hparams.imputer} not implemented!')

    X_test_imp = asnumpy(X_test_imp)

    return X_test_imp

def compute_imputation_metric(X_true, M, X_imps, *, metric_name, scaler=None, mean_scaler=None):
    if metric_name == 'crps':
        if scaler is not None:
            X_true = X_true*scaler
            X_imps = X_imps*scaler
        if mean_scaler is not None:
            X_true = X_true + mean_scaler
            X_imps = X_imps + mean_scaler

        shape = X_imps.shape
        X_true = X_true.reshape(shape[0], -1)
        X_imps = X_imps.reshape(shape[0], shape[1], -1)
        M = M.reshape(shape[0], -1)
        metric_value = crps(X_imps, X_true, M)
        metric_value = metric_value.reshape(shape[2:])

    elif metric_name == 'normalised_crps':
        if scaler is not None:
            X_true = X_true*scaler
            X_imps = X_imps*scaler
        if mean_scaler is not None:
            X_true = X_true + mean_scaler
            X_imps = X_imps + mean_scaler

        shape = X_imps.shape
        X_true = X_true.reshape(shape[0], -1)
        X_imps = X_imps.reshape(shape[0], shape[1], -1)
        M = M.reshape(shape[0], -1)
        metric_value = normalised_crps(X_imps, X_true, M)

    elif metric_name == 'rmse':
        metric_value = rmse(X_imps, X_true, M, scaler=scaler)
    elif metric_name == 'mae':
        metric_value = mae(X_imps, X_true, M, scaler=scaler)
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
        # pykeops_cache_dir = None
    else:
        experiment_dir = f'{hparams.default_root_dir}/{experiment_subdir}'
        # # Running on cluster. Use per-experiment pykeops caches to avoid concurrency issues.
        # pykeops_cache_dir = f'{hparams.default_root_dir}/pykeops_cache/{experiment_subdir}'
        # pykeops.set_build_folder(pykeops_cache_dir)
        # pykeops.clean_pykeops()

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
    datamodule.setup('test')
    # Get all the test data
    # test_data = []
    # for i in range(len(datamodule.test_data)):
    #     test_data.append(datamodule.test_data[i])
    # test_data = [np.stack(m) for m in tuple(zip(*test_data))]
    test_data = datamodule.test_data[:]

    # Get details of the data
    X_test, M_test, I_test = test_data[0], test_data[hparams.missing_data_tensor_idx], test_data[-1]
    Mtrue_test = test_data[hparams.truemissing_data_tensor_idx]
    if isinstance(X_test, torch.Tensor):
        X_test = asnumpy(X_test)
    if isinstance(M_test, torch.Tensor):
        M_test = asnumpy(M_test)
        # Make sure that the Missingness mask is bool
        M_test = M_test.astype(bool)
    if isinstance(Mtrue_test, torch.Tensor):
        Mtrue_test = asnumpy(Mtrue_test)
        # Make sure that the Missingness mask is bool
        Mtrue_test = Mtrue_test.astype(bool)

    # Since the data has missingness, we have to only evaluate imputations on the imputable subset
    imputable_points = (~M_test) ^ (~Mtrue_test)
    # For some data-sets with overlapping time-steps, we might want to avoid evaluating on the overlapping parts twice
    if hparams.use_eval_cutoff:
        cut_off = test_data[hparams.eval_cutoff_data_tensor_idx]
        for i in range(len(cut_off)):
            imputable_points[i, ..., 0:cut_off[i].item()] = False

    mean_scaler = None
    scaler = None
    if hparams.use_metric_scalers:
        mean_scaler = datamodule.orig_train_data.train_mean
        scaler = datamodule.orig_train_data.train_std

    # The instantiation steps might be different for different models.
    # Hence we reset the seed before training such that the seed at the start of lightning setup is the same.
    reset_seed()

    logger = TensorBoardLogger(experiment_dir)

    # Impute the data
    start_imp = datetime.datetime.fromtimestamp(time.time())
    X_test_imp = impute(hparams, X_test, M_test,
                        cfm=cfm_model, csdi=csdi_model,
                        )
    end_imp = datetime.datetime.fromtimestamp(time.time())
    total_time = relativedelta.relativedelta(end_imp, start_imp)
    print('Finished imputation in', "%d days, %d hours, %d minutes and %d seconds"
          % (total_time.days, total_time.hours, total_time.minutes, total_time.seconds))
    time_delta = (end_imp - start_imp)
    logger.log_metrics({"imputation_time_seconds": time_delta.seconds, "imputation_time_microseconds": time_delta.microseconds})

    # Eval imputations
    for i, metric in enumerate(hparams.metrics):
        print('Evaluating:', metric)
        X_test_imp_copy = X_test_imp.copy()
        X_test_copy = X_test.copy()

        # Print duration
        start = datetime.datetime.fromtimestamp(time.time())
        loss = compute_imputation_metric(X_test_copy, ~imputable_points, X_test_imp_copy,
                                         metric_name=metric,
                                         scaler=scaler, mean_scaler=mean_scaler)
        end = datetime.datetime.fromtimestamp(time.time())
        total_time = relativedelta.relativedelta(end, start)
        print('Finished in', "%d days, %d hours, %d minutes and %d seconds" % (total_time.days, total_time.hours, total_time.minutes, total_time.seconds))

        logger.finalize('success')

        print('Avg loss:', np.nanmean(loss))
        if isinstance(loss, np.ndarray) and loss.size != 1:
            print('Avg loss stderr:', np.nanstd(loss, ddof=0)/ (len(loss)**0.5))
        print()

        # Save scores
        if not os.path.exists(experiment_dir):
            os.makedirs(experiment_dir)
        np.savez(os.path.join(experiment_dir, f'{metric}.npz'),
                 loss=loss)

    # # Delete per-experiment pykeops cache
    # if pykeops_cache_dir is not None:
    #     print('Removing pykeops cache:', pykeops_cache_dir)
    #     shutil.rmtree(pykeops_cache_dir)

if __name__ == '__main__':
    parser = build_argparser()

    # Parse arguments
    hparams = parser.parse_args()

    run(hparams)
