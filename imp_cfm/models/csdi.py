from typing import Any

import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
from einops import repeat, rearrange

from imp_cfm.utils.mask_generator import MaskGeneratorBase


class CSDI(pl.LightningModule):
    """Adapted from https://github.com/ermongroup/CSDI/"""

    def __init__(self,
                 dim,
                 mask_generator: MaskGeneratorBase,
                 diffusion_net: nn.Module,
                 diffusion_schedule: str,
                 diffusion_num_steps: int,
                 diffusion_beta_start: float,
                 diffusion_beta_end: float,
                 opt_lr: float,
                 opt_weight_decay: float,
                 *args: pl.Any,
                 cond_on_target: bool = False,
                 opt_use_amsgrad: bool = False,
                 opt_use_lr_scheduler: bool = False,
                 opt_max_scheduler_steps: int = -1,
                 lr_scheduler: str = None,
                 hist_pattern_mask_data_idx: int = None,
                 **kwargs: pl.Any):
        super().__init__(*args, **kwargs)
        self.save_hyperparameters()

        self.dim = dim
        self.diffusion_net = diffusion_net
        self.mask_generator = mask_generator

        # Parameters for diffusion objectives
        if self.hparams.diffusion_schedule == "quad":
            self.beta = np.linspace(
                self.hparams.diffusion_beta_start ** 0.5, self.hparams.diffusion_beta_end ** 0.5, self.hparams.diffusion_num_steps
            ) ** 2
        elif self.hparams.diffusion_schedule == "linear":
            self.beta = np.linspace(
                self.hparams.diffusion_beta_start, self.hparams.diffusion_beta_end, self.hparams.diffusion_num_steps
            )
        else:
            raise ValueError(f"Unknown diffusion schedule: {self.hparams.diffusion_schedule}")

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1)

    def preprocess_batch(self, X, M, *, hist_pattern_mask=None):
        """Converts a batch of data into matched a random pair of (x0, x1)"""
        target_mask, cond_mask = self.mask_generator(M, hist_pattern_mask=hist_pattern_mask)
        # Assume a standard normal
        x1 = X * target_mask
        x1_cond = X * cond_mask
        return x1, target_mask, x1_cond, cond_mask

    def step(self, X, M, Y, training: bool, *, hist_pattern_mask=None):
        """Computes the loss on a batch of data."""
        x1_targ, target_mask, x1_cond, cond_mask = self.preprocess_batch(X, M, hist_pattern_mask=hist_pattern_mask)
        # assert torch.all(torch.logical_xor(target, cond) == M)
        shape = X.shape
        B = shape[0]

        # Sample diffusion timestep
        t = torch.randint(0, self.hparams.diffusion_num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch.to(self.device)[t]  # (B,1)

        # Sample noise and generate noisy observation
        # NOTE: the original CSDI implementation is incorrect according to their figure 2.
        # They would pass pure noise for elements that are missing in the data set.
        # But their figure shows that it should be a 0 for those dimensions, which makes more sense.
        # Hence, we follow their figure 2.
        noise = torch.randn_like(X)
        noisy_x1_targ = (current_alpha ** 0.5) * x1_targ.reshape(B, -1) + (1.0 - current_alpha) ** 0.5 * noise.reshape(B, -1)
        noisy_x1_targ = noisy_x1_targ.reshape(*shape)
        noisy_x1_targ = noisy_x1_targ * target_mask

        # Predict using denoising model
        cond_args = {
            'target_mask': target_mask,
            'x1_cond': x1_cond,
            'cond_mask': cond_mask,
        }
        if self.hparams.cond_on_target:
            cond_args['y_cond'] = Y
        predicted = self.diffusion_net(t, noisy_x1_targ, args=cond_args)

        # Compute loss
        sq_loss = torch.nn.functional.mse_loss(noise, predicted, reduction='none') * target_mask
        # Avoid division by zero
        num_target_vars = target_mask.sum(-1)
        non_zero_targets = num_target_vars != 0
        loss = sq_loss.sum(-1)[non_zero_targets] / num_target_vars[non_zero_targets]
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
            {'params': self.diffusion_net.parameters(),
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

    def sample_imputations(self, X, M, Y, num_imps):
        target_mask = ~M
        cond_mask = M

        # Repeat data for multiple imputations
        target_mask = repeat(target_mask, '... -> ... k', k=num_imps)
        x1_cond = X*cond_mask
        x1_cond = repeat(x1_cond, '... -> ... k', k=num_imps)
        cond_mask = repeat(cond_mask, '... -> ... k', k=num_imps)

        # Flatten imputation dim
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

        # Sample noise, assume standard normal base distribution
        # Set conditional dimensions to 0
        x_target = torch.randn_like(x1_cond)*target_mask

        # Solve the discretised SDE to obtain samples
        for t in range(self.hparams.diffusion_num_steps - 1, -1, -1):
            # Predict noise
            predicted = self.diffusion_net(t, x_target, args=cond_args)

            # Construct denoised sample
            coeff1 = 1 / self.alpha_hat[t] ** 0.5
            coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
            x_target = coeff1 * (x_target - coeff2 * predicted)

            if t > 0:
                noise = torch.randn_like(x_target)
                sigma = (
                    (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                ) ** 0.5
                x_target += sigma * noise

            # Set conditional dimensions to 0
            x_target = x_target*target_mask

        # Rearrange
        imp = rearrange(x_target, '(b k) ... -> b k ...', k=num_imps)

        # Create imputation
        X_imp = (X*M).unsqueeze(1) + imp*(~M).unsqueeze(1)

        return X_imp
