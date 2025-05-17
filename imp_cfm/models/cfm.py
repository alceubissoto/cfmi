from typing import Any

import torch
import torch.nn as nn
import torchcfm
import pytorch_lightning as pl
from einops import repeat, rearrange

from imp_cfm.utils.mask_generator import MaskGeneratorBase


class ConditionalFlowMatching(pl.LightningModule):
    def __init__(self,
                 dim: int,
                 mask_generator: MaskGeneratorBase,
                 flow_matcher: torchcfm.conditional_flow_matching.ConditionalFlowMatcher,
                 vector_field_net: nn.Module,
                 opt_lr: float,
                 opt_weight_decay: float,
                 *args: pl.Any,
                 cond_on_target: bool = False,
                 opt_use_amsgrad: bool = False,
                 opt_use_lr_scheduler: bool = False,
                 opt_max_scheduler_steps: int = -1,
                 lr_scheduler: str = None,
                 hist_pattern_mask_data_idx: int = None,
                 **kwargs: pl.Any) -> None:
        super().__init__(*args, **kwargs)
        self.save_hyperparameters()

        self.dim = dim
        self.vector_field_net = vector_field_net
        self.flow_matcher = flow_matcher
        self.mask_generator = mask_generator

    def preprocess_batch(self, X, M, *, hist_pattern_mask=None):
        """Converts a batch of data into matched a random pair of (x0, x1)"""
        target_mask, cond_mask = self.mask_generator(M, hist_pattern_mask=hist_pattern_mask)
        # Assume a standard normal
        x0 = torch.randn_like(X)*target_mask
        x1 = X * target_mask
        x1_cond = X * cond_mask
        return x0, x1, target_mask, x1_cond, cond_mask

    def step(self, X, M, Y, training: bool, *, hist_pattern_mask=None):
        """Computes the loss on a batch of data."""
        x0, x1, target_mask, x1_cond, cond_mask = self.preprocess_batch(X, M, hist_pattern_mask=hist_pattern_mask)
        # assert torch.all(torch.logical_xor(target, cond) == M)

        # Sample the intermediate distributions and compute their vector field
        t, xt, ut = self.flow_matcher.sample_location_and_conditional_flow(x0, x1)
        # Make sure missing/cond dimensions are set to 0
        xt = xt * target_mask
        ut = ut * target_mask

        # Compute the approximate vector field
        cond_args = {
            'target_mask': target_mask,
            'x1_cond': x1_cond,
            'cond_mask': cond_mask,
        }
        if self.hparams.cond_on_target:
            cond_args['y_cond'] = Y
        vt = self.vector_field_net(t, xt, args=cond_args)

        # Compute MSE
        sq_loss = torch.nn.functional.mse_loss(vt, ut, reduction='none')
        # Avoid division by zero
        num_target_vars = target_mask.reshape(M.shape[0], -1).sum(-1)
        non_zero_targets = num_target_vars != 0
        loss = sq_loss.reshape(X.shape[0], -1).sum(-1)[non_zero_targets] / num_target_vars[non_zero_targets]
        # Average over data-points
        loss = loss.mean()

        return loss

    def training_step(self, batch: Any, batch_idx: int):
        X, M, Y = batch[:3]
        hist_pattern_mask = None
        if (hasattr(self.hparams, 'hist_pattern_mask_data_idx')
            and self.hparams.hist_pattern_mask_data_idx is not None):
            hist_pattern_mask = batch[self.hparams.hist_pattern_mask_data_idx]
        loss = self.step(X, M, Y, training=True, hist_pattern_mask=hist_pattern_mask)
        self.log('loss/train', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int):
        X, M, Y = batch[:3]
        hist_pattern_mask = None
        if (hasattr(self.hparams, 'hist_pattern_mask_data_idx')
            and self.hparams.hist_pattern_mask_data_idx is not None):
            hist_pattern_mask = batch[self.hparams.hist_pattern_mask_data_idx]
        loss = self.step(X, M, Y, training=False, hist_pattern_mask=hist_pattern_mask)
        self.log('loss/val', loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        #TODO: would be good to exclude the BatchNorm layers from weight decay (and perhaps bias)
        # https://discuss.pytorch.org/t/weight-decay-in-the-optimizers-is-a-bad-idea-especially-with-batchnorm/16994/3
        optimizer = torch.optim.AdamW([
            {'params': self.vector_field_net.parameters(),
             'amsgrad': self.hparams.opt_use_amsgrad,
             'lr': self.hparams.opt_lr,
             'weight_decay': self.hparams.opt_weight_decay},
        ])

        opts = {
            'optimizer': optimizer
        }

        if self.hparams.opt_use_lr_scheduler:
            if not hasattr(self.hparams, 'lr_scheduler') or self.hparams.lr_scheduler is None or self.hparams.lr_scheduler == 'cosine':
                max_steps = self.hparams.opt_max_scheduler_steps if self.hparams.opt_max_scheduler_steps != -1 else self.trainer.estimated_stepping_batches
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max_steps, eta_min=self.hparams.opt_lr*1e-5, last_epoch=-1)

                opts['lr_scheduler'] = {
                    'scheduler': sched,
                    'interval': 'step',
                    'frequency': 1,
                }
            elif self.hparams.lr_scheduler == 'multistep':
                max_steps = self.hparams.opt_max_scheduler_steps if self.hparams.opt_max_scheduler_steps != -1 else self.trainer.estimated_stepping_batches

                sched = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(0.75*max_steps), int(0.9*max_steps)], gamma=0.1)

                opts['lr_scheduler'] = {
                    'scheduler': sched,
                    'interval': 'step',
                    'frequency': 1,
                }
            else:
                raise ValueError(f"Unknown lr_scheduler: {self.hparams.lr_scheduler}")

        return opts

    def sample_imputations(self, X, M, Y, num_imps, num_t, solver):
        target_mask = ~M
        cond_mask = M

        # Construct solver:
        solver = solver(
                vector_field=self.vector_field_net,
                dim=self.dim,
        )

        # Assume a standard normal # TODO: refactor this assumption
        target_mask = repeat(target_mask, '... -> ... k', k=num_imps)
        x0 = torch.randn(*X.shape, num_imps, device=X.device)*target_mask
        x1_cond = X*cond_mask
        x1_cond = repeat(x1_cond, '... -> ... k', k=num_imps)
        cond_mask = repeat(cond_mask, '... -> ... k', k=num_imps)

        # Flatten imputation dim
        x0 = rearrange(x0, 'b ... k -> (b k) ...')
        target_mask = rearrange(target_mask, 'b ... k -> (b k) ...')
        x1_cond = rearrange(x1_cond, 'b ... k -> (b k) ...')
        cond_mask = rearrange(cond_mask, 'b ... k -> (b k) ...')
        cond_args = {
            'target_mask': target_mask,
            'x1_cond': x1_cond,
            'cond_mask': cond_mask,
        }
        if self.hparams.cond_on_target:
            y_cond = repeat(Y, '... -> ... k', k=num_imps)
            y_cond = rearrange(y_cond, 'b ... k -> (b k) ...')
            cond_args['y_cond'] = y_cond

        # TODO: Not using them for now. I think they are for log-likelihood computation
        val_augmentations = None
        # val_augmentations = AugmentationModule(
        #     # cnf_estimator=None,
        #     l1_reg=1,
        #     l2_reg=1,
        #     squared_l2_reg=1,
        # )
        # aug_dims = val_augmentations.aug_dims
        # solver = solver(self.vector_field_net, self.dim)
        solver.augmentations = val_augmentations

        t_span = torch.linspace(0, 1, num_t)

        ode_out = solver.odeint(x0, t_span, args=cond_args)
        imp = ode_out[-1]

        # Rearrange
        imp = rearrange(imp, '(b k) ... -> b k ...', k=num_imps)

        # Create imputation
        X_imp = (X*M).unsqueeze(1) + imp*(~M).unsqueeze(1)

        return X_imp

    def log_prob(self, X, M, Y, num_t, solver):
        target_mask = ~M
        cond_mask = M

        x1_targ = X*target_mask
        x1_cond = X*cond_mask

        cond_args = {
            'target_mask': target_mask,
            'x1_cond': x1_cond,
            'cond_mask': cond_mask,
        }
        if self.hparams.cond_on_target:
            cond_args['y_cond'] = Y

        # Construct solver:
        solver = solver(
                vector_field=self.vector_field_net,
                dim=self.dim,
        )
        # Augment the ODE solver to compute the Jacobian
        val_augmentations = AugmentationModule(
            cnf_estimator="exact",
        )
        aug_dims = val_augmentations.aug_dims
        solver.augmentations = val_augmentations

        # Solve the ODE in reverse
        t_span = torch.linspace(1, 0, num_t)
        ode_out = solver.odeint(x1_targ, t_span, args=cond_args)

        # Assume a standard normal # TODO: refactor this assumption
        x0 = ode_out[0][-1]
        x0_logprob = (torch.distributions.Normal(0, 1).log_prob(x0)*target_mask).sum(-1)
        log_jacdet = ode_out[1][-1][..., 0]#.sum(0)

        # Compute the log-probability
        x0_logprob = x0_logprob - log_jacdet

        return x0_logprob

# TODO: clean-up the below (mostly) copy-pasted code!

class AugmentationModule(nn.Module):
    """Class orchestrating augmentations.

    Also establishes order.

    Adapted from: https://github.com/atong01/conditional-flow-matching/blob/main/runner/src/models/components/augmentation.py#L139-L212
    """

    def __init__(
        self,
        cnf_estimator: str = None,
    ) -> None:
        super().__init__()
        self.cnf_estimator = cnf_estimator
        names = []
        coeffs = []
        regs = []
        if cnf_estimator == "exact":
            names.append("log_prob")
            coeffs.append(1)
            regs.append(CNFReg(None, noise_dist=None))
        self.names = names
        self.coeffs = torch.tensor(coeffs)
        self.regs = torch.nn.ModuleList(regs)
        assert len(self.coeffs) == len(self.regs)
        self.aug_dims = len(self.coeffs)
        self.augmenter = Augmenter(augment_idx=1, augment_dims=self.aug_dims)

    def forward(self, x):
        """Separates and adds together losses."""
        # if x.dim() > 2:
        # augmentation is broken, return regs = 0 for now
        #   reg = torch.zeros(1).type_as(x)
        #    return reg, x
        if self.cnf_estimator is None:
            if self.aug_dims == 0:
                reg = torch.zeros(1).type_as(x)
            else:
                aug, x = x[:, : self.aug_dims], x[:, self.aug_dims :]
                reg = aug * self.coeffs
            return reg, x
        delta_logprob, aug, x = x[:, :1], x[:, 1 : self.aug_dims], x[:, self.aug_dims :]
        reg = aug * self.coeffs[1:].to(aug)
        if self.aug_dims == 1:
            reg = torch.zeros(1).type_as(x)
        return delta_logprob, reg, x

class Sequential(nn.Sequential):
    """A sequential module which handles multiple inputs."""

    def forward(self, *input, args):
        for module in self._modules.values():
            input = module(*input, args=args)
        return input

class Augmenter(nn.Module):
    """Augmentation class. Can handle several types of augmentation strategies for Neural DEs.

    :param augment_dims: number of augmented dimensions to initialize
    :type augment_dims: int
    :param augment_idx: index of dimension to augment
    :type augment_idx: int
    :param augment_func: nn.Module applied to the input datasets of dimension `d` to determine the augmented initial condition of dimension `d + a`.
                        `a` is defined implicitly in `augment_func` e.g. augment_func=nn.Linear(2, 5) augments a 2 dimensional input with 3 additional dimensions.
    :type augment_func: nn.Module
    :param order: whether to augment before datasets [augmentation, x] or after [x, augmentation] along dimension `augment_idx`. Options: ('first', 'last')
    :type order: str
    """

    def __init__(
        self,
        augment_idx: int = 1,
        augment_dims: int = 5,
        augment_func=None,
        order="first",
    ):
        super().__init__()
        self.augment_dims, self.augment_idx, self.augment_func = (
            augment_dims,
            augment_idx,
            augment_func,
        )
        self.order = order

    def forward(self, x: torch.Tensor, ts: torch.Tensor, *, args):
        if not self.augment_func:
            x = x.reshape(x.shape[0], -1)
            new_dims = list(x.shape)
            new_dims[self.augment_idx] = self.augment_dims

            # if-else check for augmentation order
            if self.order == "first":
                x = torch.cat([torch.zeros(new_dims).to(x), x], self.augment_idx)
            else:
                x = torch.cat([x, torch.zeros(new_dims).to(x)], self.augment_idx)
        else:
            # if-else check for augmentation order
            if self.order == "first":
                x = torch.cat([self.augment_func(x).to(x), x], self.augment_idx)
            else:
                x = torch.cat([x, self.augment_func(x).to(x)], self.augment_idx)
        return x, ts

class AugmentedVectorField(nn.Module):
    """NeuralODE but augmented state.

    Preprends Augmentations to state for easy integration over time
    """

    def __init__(self, net, augmentation_list: nn.ModuleList, dim):
        super().__init__()
        self.net = net
        self.dim = dim
        self.augmentation_list = augmentation_list

    def forward(self, t, state, augmented_input=True, *args, **kwargs):
        n_aug = len(self.augmentation_list)

        class SharedContext:
            pass

        with torch.set_grad_enabled(True):
            # first dimensions reserved for augmentations
            x = state
            if augmented_input:
                x = x[:, n_aug:].requires_grad_(True)

            # the neural network will handle the data-dynamics here
            if isinstance(self.dim, int):
                dx = self.net(t, x.reshape(-1, self.dim), **kwargs)
            else:
                dx = self.net(t, x.reshape(-1, *self.dim), **kwargs)
            if n_aug == 0:
                return dx
            dx = dx.reshape(dx.shape[0], -1)
            # x_out = x_out.squeeze(dim=1)

            augs = [aug_fn(t, x, dx, SharedContext) for aug_fn in self.augmentation_list]
            augs = torch.stack(augs, dim=1)
        # `+ 0*state` has the only purpose of connecting state[:, 0] to autograd graph
        return torch.cat([augs, dx], 1) + (0 * state if augmented_input else 0)

class RegularizationFunc(nn.Module):
    def forward(self, t, x, dx, context) -> torch.Tensor:
        """Outputs a batch of scaler regularizations."""
        raise NotImplementedError

def autograd_trace(x_out, x_in, **kwargs):
    """Standard brute-force means of obtaining trace of the Jacobian, O(d) calls to autograd."""
    trJ = 0.0
    for i in range(x_in.shape[1]):
        trJ += torch.autograd.grad(x_out[:, i].sum(), x_in, allow_unused=False, create_graph=True)[
            0
        ][:, i]
    return trJ

def hutch_trace(x_out, x_in, noise=None, **kwargs):
    """Hutchinson's trace Jacobian estimator, O(1) call to autograd."""
    noise = torch.randn_like(x_in)
    jvp = torch.autograd.grad(x_out, x_in, noise, create_graph=True)[0]
    trJ = torch.einsum("bi,bi->b", jvp, noise)
    return trJ

class CNFReg(RegularizationFunc):
    def __init__(self, trace_estimator=None, noise_dist=None):
        super().__init__()
        self.trace_estimator = autograd_trace
        if trace_estimator == "hutch":
            self.trace_estimator = hutch_trace
        self.noise_dist, self.noise = noise_dist, None

    def forward(self, t, x, dx, context):
        # TODO we could check if jac is in the context to speed up
        return -self.trace_estimator(dx, x) #+ 0 * x NOTE: removed this, not sure why we need this?
