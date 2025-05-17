
import math
from functools import partial

import numpy as np
import pandas as pd
import scipy.stats
import scipy.linalg
import torch
import geomloss
import ot
import properscoring
import statsmodels.api as sm

from tqdm import trange
from einops import rearrange, repeat, asnumpy, reduce
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, LinearRegression

from imp_cfm.dependencies.otimputation.otimputer import \
    pick_epsilon as pick_epsilon_sinkhorn
from imp_cfm.dependencies.otimputation.otimputer import nanmean, quantile

#
# Helper
#

def pick_blur(X, quant=0.5, max_points=2000):
    """
        Returns a quantile of the pairwise squared distances in X.
        Used to select a regularization parameter for MMD distances (Gaussian/Laplacian).

    Parameters
    ----------
    X : torch.DoubleTensor or torch.cuda.DoubleTensor, shape (n, d)
        Input data on which distances will be computed.

    quant : float, default = 0.5
        Quantile to return (default is median).

    max_points : int, default = 2000
        If the length of X is larger than max_points, estimate the quantile on a random subset of size max_points to
        avoid memory overloads.

    Returns
    -------
        epsilon: float

    """
    means = nanmean(X, 0)
    X_ = X.clone()
    mask = torch.isnan(X_)
    X_[mask] = (mask * means)[mask]

    idx = np.random.choice(len(X_), min(max_points, len(X_)), replace=False)
    X = X_[idx]
    dists = ((X[:, None] - X) ** 2).sum(2).flatten()
    dists = dists[dists > 0]

    return quantile(dists, quant, 0).item()

#
# Energy distance
#

def energymmd(X_imp, X_true, *, backend='auto', verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    print('Backend:', backend)

    loss = geomloss.SamplesLoss("energy", backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    with torch.inference_mode():
        return asnumpy(loss(X_imp, X_true))

def energymmd_per_imputation(X_imp, X_true, *, backend='auto', batch_size=None, verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    print('Backend:', backend)

    loss = geomloss.SamplesLoss("energy", backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k ... -> k b ...')

    if batch_size is None:
        batch_size = X_imp.shape[0]
    print(f'Batch size: {batch_size}')

    losses = []
    for batch_idx in trange(math.ceil(X_imp.shape[0]/batch_size)):
        X_imp_i = X_imp[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_imp.shape[0])]
        X_true_i = repeat(X_true, 'b d -> k b d', k=X_imp_i.shape[0])
        if not X_imp_i.is_contiguous():
            X_imp_i = X_imp_i.contiguous()
        if not X_true_i.is_contiguous():
            X_true_i = X_true_i.contiguous()

        with torch.inference_mode():
            losses.append(asnumpy(loss(X_imp_i, X_true_i)))

    losses = np.concatenate(losses, axis=0)
    return losses

#
# Gaussian MMD
#

def gaussianmmd_autoblur(X_imp, X_true, *, backend='auto', verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    blur = pick_blur(X_true)
    print(f'Gaussian blur auto-picked: {blur}')
    print('Backend:', backend)

    loss = geomloss.SamplesLoss("gaussian", blur=blur, backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    with torch.inference_mode():
        return asnumpy(loss(X_imp, X_true))

def gaussianmmd_per_imputation_autoblur(X_imp, X_true, *, backend='auto', batch_size=None, verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    blur = pick_blur(X_true)
    print(f'Gaussian blur auto-picked: {blur}')
    print('Backend:', backend)

    loss = geomloss.SamplesLoss("gaussian", blur=blur, backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k ... -> k b ...')

    if batch_size is None:
        batch_size = X_imp.shape[0]
    print(f'Batch size: {batch_size}')

    losses = []
    for batch_idx in trange(math.ceil(X_imp.shape[0]/batch_size)):
        X_imp_i = X_imp[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_imp.shape[0])]
        X_true_i = repeat(X_true, 'b d -> k b d', k=X_imp_i.shape[0])
        if not X_imp_i.is_contiguous():
            X_imp_i = X_imp_i.contiguous()
        if not X_true_i.is_contiguous():
            X_true_i = X_true_i.contiguous()

        with torch.inference_mode():
            losses.append(asnumpy(loss(X_imp_i, X_true_i)))

    losses = np.concatenate(losses, axis=0)
    return losses

#
# Laplacian MMD
#

def laplacianmmd_autoblur(X_imp, X_true, *, backend='auto', verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    blur = pick_blur(X_true)
    print(f'Laplacian blur auto-picked: {blur}')
    print('Backend:', backend)

    loss = geomloss.SamplesLoss("laplacian", blur=blur, backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    with torch.inference_mode():
        return asnumpy(loss(X_imp, X_true))

def laplacianmmd_per_imputation_autoblur(X_imp, X_true, *, backend='auto', batch_size=None, verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    blur = pick_blur(X_true)
    print(f'Laplacian blur auto-picked: {blur}')
    print('Backend:', backend)

    loss = geomloss.SamplesLoss("laplacian", blur=blur, backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k ... -> k b ...')

    if batch_size is None:
        batch_size = X_imp.shape[0]
    print(f'Batch size: {batch_size}')

    losses = []
    for batch_idx in trange(math.ceil(X_imp.shape[0]/batch_size)):
        X_imp_i = X_imp[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_imp.shape[0])]
        X_true_i = repeat(X_true, 'b d -> k b d', k=X_imp_i.shape[0])
        if not X_imp_i.is_contiguous():
            X_imp_i = X_imp_i.contiguous()
        if not X_true_i.is_contiguous():
            X_true_i = X_true_i.contiguous()

        with torch.inference_mode():
            losses.append(asnumpy(loss(X_imp_i, X_true_i)))

    losses = np.concatenate(losses, axis=0)
    return losses

#
# Sinkhorn
#

def sinkhorn_autoblur(X_imp, X_true, *, backend='auto', scaling=0.9, verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    blur = pick_epsilon_sinkhorn(X_true)
    print(f'Sinkhorn blur auto-picked: {blur}')
    print('Backend:', backend)

    loss = geomloss.SamplesLoss("sinkhorn", blur=blur, scaling=scaling, backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    with torch.inference_mode():
        return asnumpy(loss(X_imp, X_true))

def sinkhorn_per_imputation_autoblur(X_imp, X_true, *, backend='auto', scaling=0.9, batch_size=None, verbose=False):
    if isinstance(X_imp, np.ndarray):
        X_imp = torch.tensor(X_imp)
    if isinstance(X_true, np.ndarray):
        X_true = torch.tensor(X_true)

    blur = pick_epsilon_sinkhorn(X_true)
    print(f'Sinkhorn blur auto-picked: {blur}')
    print('Backend:', backend)

    loss = geomloss.SamplesLoss("sinkhorn", blur=blur, scaling=scaling, backend=backend, verbose=verbose)

    X_imp = rearrange(X_imp, 'b k ... -> k b ...')

    if batch_size is None:
        batch_size = X_imp.shape[0]
    print(f'Batch size: {batch_size}')

    losses = []
    for batch_idx in trange(math.ceil(X_imp.shape[0]/batch_size)):
        X_imp_i = X_imp[batch_size*batch_idx:min(batch_size*(batch_idx+1), X_imp.shape[0])]
        X_true_i = repeat(X_true, 'b d -> k b d', k=X_imp_i.shape[0])
        if not X_imp_i.is_contiguous():
            X_imp_i = X_imp_i.contiguous()
        if not X_true_i.is_contiguous():
            X_true_i = X_true_i.contiguous()

        with torch.inference_mode():
            losses.append(asnumpy(loss(X_imp_i, X_true_i)))

    losses = np.concatenate(losses, axis=0)
    return losses

#
# Wasserstein-1 (1d)
#

def wasserstein1_1d(X_imp, X_true):
    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    losses = []
    for d in trange(X_true.shape[-1], desc='Computing wasserstein1 for each dimension separately'):
        X_true_d = X_true[:, d]
        X_imp_d = X_imp[:, d]

        losses.append(scipy.stats.wasserstein_distance(X_true_d, X_imp_d))
    return np.array(losses)

def wasserstein1_1d_per_imputation(X_imp, X_true):
    X_imp = rearrange(X_imp, 'b k d -> k b d')

    losses = []
    for k in trange(X_imp.shape[0], desc='Computing wasserstein1 for each imputation separately'):
        losses_per_imp = []
        for d in trange(X_true.shape[-1], desc='Computing wasserstein1 for each dimension separately'):
            X_true_d = X_true[:, d]
            X_imp_d = X_imp[k, :, d]

            losses_per_imp.append(scipy.stats.wasserstein_distance(X_true_d, X_imp_d))
        losses.append(np.stack(losses_per_imp))
    losses = rearrange(losses, 'k d -> k d')
    return losses

#
# Wasserstein-2 (multivariate)
#

def wasserstein2_multivariate(X_imp, X_true, M):
    M = M.sum(-1) > 1
    nimp_true = M.sum().item()
    nimp = M*X_imp.shape[1]
    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    dists = ((X_imp[M][:, None] - X_true[M]) ** 2).sum(2) / 2.

    return ot.emd2(np.ones(nimp) / nimp,
                   np.ones(nimp_true) / nimp_true,
                   dists.cpu().numpy())

def wasserstein2_multivariate_per_imputation(X_imp, X_true, M):
    M = M.sum(-1) > 1
    nimp = M.sum().item()
    X_imp = rearrange(X_imp, 'b k d -> k b d')

    losses = []
    for k in trange(X_imp.shape[0], desc='Computing W2 per imputation'):
        dists = ((X_imp[k][M][:, None] - X_true[M]) ** 2).sum(2) / 2.

        loss = ot.emd2(np.ones(nimp) / nimp,
                       np.ones(nimp) / nimp,
                       dists)
        losses.append(loss)

    return np.stack(losses)
#
# Bures
#

def bures_correlations(X_imp, X_true):
    X_imp = rearrange(X_imp, 'b k d -> (b k) d')

    # mean_truth = np.mean(X_true, axis=0)
    cov_truth = np.cov(X_true, rowvar=False)
    # mean = np.mean(X_imp, axis=0)
    cov = np.cov(X_imp, rowvar=False)

    cov_truth_sqrt = scipy.linalg.sqrtm(cov_truth)
    bures = np.sqrt(np.trace(cov_truth + cov
                            - 2*scipy.linalg.sqrtm(cov_truth_sqrt
                                                   @ cov
                                                   @ cov_truth_sqrt)))

    return bures

def bures_correlations_per_imputation(X_imp, X_true):
    X_imp = rearrange(X_imp, 'b k d -> k b d')

    all_bures = []
    for k in range(X_imp.shape[0]):
        # mean_truth = np.mean(X_true, axis=0)
        cov_truth = np.cov(X_true, rowvar=False)
        # mean = np.mean(X_imp[k], axis=0)
        cov = np.cov(X_imp[k], rowvar=False)

        cov_truth_sqrt = scipy.linalg.sqrtm(cov_truth)
        bures = np.sqrt(np.trace(cov_truth + cov
                                - 2*scipy.linalg.sqrtm(cov_truth_sqrt
                                                    @ cov
                                                    @ cov_truth_sqrt)))

        all_bures.append(bures)

    return np.stack(all_bures, axis=0)

#
# Continuous ranked probability score (CRPS)
#

def crps(X_imp, X_true, M):
    B = X_imp.shape[0]
    M_not = ~M

    # We will compute CRPS for each data-point at each feature dimension
    X_imp = rearrange(X_imp, 'b k d -> k (b d)')
    X_true = rearrange(X_true, 'b d -> (b d)')

    # NOTE: The score for observed dimensions will be 0, so we can ignore them
    scores = properscoring.crps_ensemble(X_true, forecasts=X_imp, weights=None, issorted=False, axis=0)
    scores = rearrange(scores, '(b d) -> b d', b=B)
    scores = scores*M_not # Make sure that the observed dimensions are really 0
    scores = scores.sum(0)
    scores = scores / (M_not.sum(0))

    return scores

def normalised_crps(X_imp, X_true, M):
    """
    CRPS normalised by the total magnitude of the true values.
    """
    B = X_imp.shape[0]
    M_not = ~M
    denom = np.abs(X_true * M_not)

    # We will compute CRPS for each data-point at each feature dimension
    X_imp = rearrange(X_imp, 'b k d -> k (b d)')
    X_true = rearrange(X_true, 'b d -> (b d)')

    # NOTE: The score for observed dimensions will be 0, so we can ignore them
    scores = properscoring.crps_ensemble(X_true, forecasts=X_imp, weights=None, issorted=False, axis=0)
    scores = rearrange(scores, '(b d) -> b d', b=B)
    scores = scores*M_not # Make sure that the observed dimensions are really 0
    scores = scores.sum() / denom.sum()

    return scores

#
# RMSE
#

def rmse_per_imputation(X_imp, X_true, M):
    M_not = ~M
    M_not = M_not[:, None, :]
    X_true = X_true[:, None, :]

    se = reduce(((X_imp - X_true)**2)*M_not, 'b k ... -> b k', 'sum')
    count = reduce(M_not, 'b 1 ... -> b 1', 'sum')
    count[count == 0] = 1
    mse = (se / count)
    mse = mse.sum(0) / ((~M).sum(-1) > 0).sum(0)
    rmse = mse**0.5

    return rmse

def rmse(X_imp, X_true, M, *, scaler=None):
    M_not = ~M

    X_imp_mean = np.mean(X_imp, axis=1) # (B, K, D) -> (B, D)

    mse = ((X_imp_mean - X_true)*M_not)**2
    if scaler is not None:
        mse *= (scaler**2)
    mse = mse.sum()

    count = M_not.sum()
    rmse = (mse / count)**0.5

    return rmse

#
# MAE
#

def mae_per_imputation(X_imp, X_true, M):
    M_not = ~M
    M_not = M_not[:, None, :]
    X_true = X_true[:, None, :]

    ae = reduce(np.abs((X_imp - X_true))*M_not, 'b k ... -> b k', 'sum')
    count = reduce(M_not, 'b 1 ... -> b 1', 'sum')
    count[count == 0] = 1
    mae = (ae / count)
    mae = mae.sum(0) / ((~M).sum(-1) > 0).sum(0)

    return mae

def mae(X_imp, X_true, M, *, scaler=None):
    M_not = ~M

    X_imp_median = np.median(X_imp, axis=1) # (B, K, D) -> (B, D)

    mae = np.abs((X_imp_median - X_true)*M_not)
    if scaler is not None:
        mae *= scaler
    mae = mae.sum()

    count = M_not.sum()
    mae = mae / count

    return mae

#
# AUCROC
#

def classifier_aucroc_per_imputation(X_imp, X_true, Y_true, num_classes=2):
    # NOTE: in theory, the methods should be conditioned on Y_true
    # if this is not done, then single-imputation methods that produce
    # MAP estimate of the imputations will most likely have an advantage

    all_aucroc = []
    for k in range(X_imp.shape[1]):
        X_imp_k = X_imp[:, k, :]

        if num_classes == 2:
            # Binary classification task
            clf_imp = LogisticRegression(solver="liblinear", random_state=k).fit(X_imp_k, Y_true)

            aucroc_score = roc_auc_score(Y_true, clf_imp.predict_proba(X_imp_k)[:,1])
        elif num_classes > 2:
            # Multinomial classification task
            clf_imp = LogisticRegression(multi_class='multinomial', random_state=k).fit(X_imp_k, Y_true)

            aucroc_score = roc_auc_score(Y_true, clf_imp.predict_proba(X_imp_k), multi_class='ovo')
        else:
            # If regression task, return nan
            aucroc_score = np.nan

        all_aucroc.append(aucroc_score)

    return np.array(all_aucroc)

#
# Regression parameters
#

def regression_param_percentbias_avgwidth_coveragerate(X_imp, X_true, Y_true, *, num_classes, alpha=0.05):
    """
    Based on num_classes uses OLS, Logit, or MultinomialLogit models.

    Due to quasi-separation the results may not be robust for num_classes >= 2.
    """
    # NOTE: in theory, the imputation methods should be conditioned on Y_true.
    # If this is not done, then single-imputation methods that are most likely
    # to produce MAP estimate of the imputations will have an advantage

    # Convert to pandas dataframe
    d = X_true.shape[-1]
    X_true_pd = pd.DataFrame(X_true, columns = [str(i) for i in range(d)])
    Y_true_pd = pd.Series(Y_true, name='y')

    # Based on the num_classes, choose the appropriate model
    # Perform regression on true data.
    def fit_model(Y, X):
        l1_alpha = 0.2
        if num_classes == 0:
            return sm.OLS(Y, sm.tools.tools.add_constant(X)).fit()
        elif num_classes == 2:
            # Using l1_cvxopt_cp with alpha>0 helps with stability (but does not necessarily fix it)
            return sm.Logit(Y, sm.tools.tools.add_constant(X)).fit_regularized(method='l1_cvxopt_cp', alpha=l1_alpha)
        else:
            # Using l1_cvxopt_cp with alpha>0 helps with stability (but does not necessarily fix it)
            return sm.MNLogit(Y, sm.tools.tools.add_constant(X)).fit_regularized(method='l1_cvxopt_cp', alpha=l1_alpha)

    orig_model = fit_model(Y_true_pd, X_true_pd)
    orig_coefs = orig_model.params.to_numpy()

    avg_params = []
    avg_width = []
    cov_rate = []
    for k in range(X_imp.shape[1]):
        X_imp_k_pd = pd.DataFrame(X_imp[:, k, :], columns = [str(i) for i in range(d)])

        # Perform regression on imputed data
        model_k = fit_model(Y_true_pd, X_imp_k_pd)
        avg_params.append(model_k.params.to_numpy())

        # Compute parameter confidence intervals
        conf_int = model_k._results.conf_int(alpha)
        low_conf = conf_int[..., 0].T
        up_conf = conf_int[..., 1].T

        # Compute confidence interval width
        avg_width.append(up_conf - low_conf)

        # Compute coverage of the true parameter
        cov_rate.append((low_conf <= orig_coefs) & (orig_coefs <= up_conf))

    # Compute percent bias
    percent_bias = 100*np.abs((np.mean(np.array(avg_params), axis=0) - orig_coefs) / orig_coefs)

    # Compute average width
    avg_width = np.mean(np.array(avg_width), axis=0)

    # Compute coverage rate
    cov_rate = np.mean(np.array(cov_rate), axis=0)

    return percent_bias, avg_width, cov_rate

#
# Regression predictions
#

def regression_prediction_crps(X_imp, X_true, Y_true, *, num_classes):
    # NOTE: this metric should work even when the data was imputed without using Y_true
    # This is because we are using dummy predictions here instead, and making sure
    # that the predictions using the imputed data are consistent with the predictions using the true data
    K = X_imp.shape[1]

    # Based on the num_classes, choose the appropriate model
    if num_classes == 0:
        MODEL = LinearRegression
    elif num_classes == 2:
        MODEL = partial(LogisticRegression, solver="liblinear")
    else:
        MODEL = partial(LogisticRegression, multi_class='multinomial')

    # Fit regression model on true data
    orig_lr = MODEL().fit(X_true, Y_true)
    # Predict dummy targets on the true data
    if MODEL == LinearRegression:
        Y_pred_true = orig_lr.predict(X_true)
        Y_pred_true = Y_pred_true[..., None]
    else:
        Y_pred_true = orig_lr.predict_log_proba(X_true)

    # Make predictions on the imputed data
    X_imp = rearrange(X_imp, 'b k d -> (b k) d')
    if MODEL == LinearRegression:
        Y_pred_imp = orig_lr.predict(X_imp)
        Y_pred_imp = rearrange(Y_pred_imp, '(b k) -> k b', k=K)
        Y_pred_imp = Y_pred_imp[..., None]
    else:
        Y_pred_imp = orig_lr.predict_log_proba(X_imp)
        Y_pred_imp = rearrange(Y_pred_imp, '(b k) c -> k b c', k=K)

    # Compute CRPS per data-point and then average
    scores = properscoring.crps_ensemble(Y_pred_true, forecasts=Y_pred_imp, weights=None, issorted=False, axis=0)
    scores = np.nanmean(scores, axis=0) # Sometimes a nan may appear due to log_proba predicting e.g. -inf

    return scores
