from typing import Optional, Union, Callable

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .neural_nets import TimeEmbeddingNet, ACTIVATIONS


class TransformerEncoderLayerWithContextForFeedforward(nn.TransformerEncoderLayer):
    def __init__(self, d_model: int, nhead: int, *args, dim_feedforward: int = 2048, **kwargs):
        super().__init__(d_model, nhead, *args, dim_feedforward=dim_feedforward, **kwargs)

        factory_kwargs = {'device': kwargs.__getitem__('device') if 'device' in kwargs else None,
                          'dtype': kwargs.__getitem__('dtype') if 'dtype' in kwargs else None}
        self.linear_context_projection1 = torch.nn.Linear(d_model,
                                                          dim_feedforward,
                                                          bias=True,
                                                          **factory_kwargs)
        self.linear_context_projection2 = torch.nn.Linear(dim_feedforward,
                                                          d_model,
                                                          bias=True,
                                                          **factory_kwargs)

    def forward(
            self,
            src: Tensor,
            context: Optional[Tensor] = None,
            src_mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: bool = False) -> Tensor:
        r"""Override with additional context input to the feedforward layer.

        Pass the input through the encoder layer.

        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``src mask``.
                Default: ``False``.
                Warning:
                ``is_causal`` provides a hint that ``src_mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in Transformer class.
        """
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype
        )

        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf
        why_not_sparsity_fast_path = ''
        if not src.dim() == 3:
            why_not_sparsity_fast_path = f"input not batched; expected src.dim() of 3 but got {src.dim()}"
        elif self.training:
            why_not_sparsity_fast_path = "training is enabled"
        elif not self.self_attn.batch_first :
            why_not_sparsity_fast_path = "self_attn.batch_first was not True"
        elif not self.self_attn._qkv_same_embed_dim :
            why_not_sparsity_fast_path = "self_attn._qkv_same_embed_dim was not True"
        elif not self.activation_relu_or_gelu:
            why_not_sparsity_fast_path = "activation_relu_or_gelu was not True"
        elif not (self.norm1.eps == self.norm2.eps):
            why_not_sparsity_fast_path = "norm1.eps is not equal to norm2.eps"
        elif src.is_nested and (src_key_padding_mask is not None or src_mask is not None):
            why_not_sparsity_fast_path = "neither src_key_padding_mask nor src_mask are not supported with NestedTensor input"
        elif self.self_attn.num_heads % 2 == 1:
            why_not_sparsity_fast_path = "num_head is odd"
        elif torch.is_autocast_enabled():
            why_not_sparsity_fast_path = "autocast is enabled"
        if not why_not_sparsity_fast_path:
            tensor_args = (
                src,
                self.self_attn.in_proj_weight,
                self.self_attn.in_proj_bias,
                self.self_attn.out_proj.weight,
                self.self_attn.out_proj.bias,
                self.norm1.weight,
                self.norm1.bias,
                self.norm2.weight,
                self.norm2.bias,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
            )

            # We have to use list comprehensions below because TorchScript does not support
            # generator expressions.
            _supported_device_type = ["cpu", "cuda", torch.utils.backend_registration._privateuse1_backend_name]
            if torch.overrides.has_torch_function(tensor_args):
                why_not_sparsity_fast_path = "some Tensor argument has_torch_function"
            elif not all((x.device.type in _supported_device_type) for x in tensor_args):
                why_not_sparsity_fast_path = ("some Tensor argument's device is neither one of "
                                              f"{_supported_device_type}")
            elif torch.is_grad_enabled() and any(x.requires_grad for x in tensor_args):
                why_not_sparsity_fast_path = ("grad is enabled and at least one of query or the "
                                              "input/output projection weights or biases requires_grad")

            if not why_not_sparsity_fast_path:
                merged_mask, mask_type = self.self_attn.merge_masks(src_mask, src_key_padding_mask, src)
                return torch._transformer_encoder_layer_fwd(
                    src,
                    self.self_attn.embed_dim,
                    self.self_attn.num_heads,
                    self.self_attn.in_proj_weight,
                    self.self_attn.in_proj_bias,
                    self.self_attn.out_proj.weight,
                    self.self_attn.out_proj.bias,
                    self.activation_relu_or_gelu == 2,
                    self.norm_first,
                    self.norm1.eps,
                    self.norm1.weight,
                    self.norm1.bias,
                    self.norm2.weight,
                    self.norm2.bias,
                    self.linear1.weight,
                    self.linear1.bias,
                    self.linear2.weight,
                    self.linear2.bias,
                    merged_mask,
                    mask_type,
                )

        x = src
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)
            x = x + self._ff_block(self.norm2(x), context=context)
        else:
            x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal=is_causal))
            x = self.norm2(x + self._ff_block(x, context=context))

        return x

    # feed forward block
    def _ff_block(self, x: Tensor, context: Optional[Tensor] = None) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        if context is not None:
            x = x + self.linear_context_projection2(self.activation(self.linear_context_projection1(context)))
        return self.dropout2(x)

class TransformerEncoderWithContextForFeedforward(nn.TransformerEncoder):
    def forward(
            self,
            src: Tensor,
            context: Optional[Tensor] = None,
            mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: Optional[bool] = None) -> Tensor:
        r"""Pass the input through the encoder layers in turn.

        Args:
            src: the sequence to the encoder (required).
            mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
            is_causal: If specified, applies a causal mask as ``mask``.
                Default: ``None``; try to detect a causal mask.
                Warning:
                ``is_causal`` provides a hint that ``mask`` is the
                causal mask. Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.

        Shape:
            see the docs in Transformer class.
        """
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(mask),
            other_name="mask",
            target_type=src.dtype
        )

        mask = F._canonical_mask(
            mask=mask,
            mask_name="mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        output = src
        convert_to_nested = False
        first_layer = self.layers[0]
        src_key_padding_mask_for_layers = src_key_padding_mask
        why_not_sparsity_fast_path = ''
        str_first_layer = "self.layers[0]"
        batch_first = first_layer.self_attn.batch_first
        if not hasattr(self, "use_nested_tensor"):
            why_not_sparsity_fast_path = "use_nested_tensor attribute not present"
        elif not self.use_nested_tensor:
            why_not_sparsity_fast_path = "self.use_nested_tensor (set in init) was not True"
        elif first_layer.training:
            why_not_sparsity_fast_path = f"{str_first_layer} was in training mode"
        elif not src.dim() == 3:
            why_not_sparsity_fast_path = f"input not batched; expected src.dim() of 3 but got {src.dim()}"
        elif src_key_padding_mask is None:
            why_not_sparsity_fast_path = "src_key_padding_mask was None"
        elif (((not hasattr(self, "mask_check")) or self.mask_check)
                and not torch._nested_tensor_from_mask_left_aligned(src, src_key_padding_mask.logical_not())):
            why_not_sparsity_fast_path = "mask_check enabled, and src and src_key_padding_mask was not left aligned"
        elif output.is_nested:
            why_not_sparsity_fast_path = "NestedTensor input is not supported"
        elif mask is not None:
            why_not_sparsity_fast_path = "src_key_padding_mask and mask were both supplied"
        elif torch.is_autocast_enabled():
            why_not_sparsity_fast_path = "autocast is enabled"

        if not why_not_sparsity_fast_path:
            tensor_args = (
                src,
                first_layer.self_attn.in_proj_weight,
                first_layer.self_attn.in_proj_bias,
                first_layer.self_attn.out_proj.weight,
                first_layer.self_attn.out_proj.bias,
                first_layer.norm1.weight,
                first_layer.norm1.bias,
                first_layer.norm2.weight,
                first_layer.norm2.bias,
                first_layer.linear1.weight,
                first_layer.linear1.bias,
                first_layer.linear2.weight,
                first_layer.linear2.bias,
            )
            _supported_device_type = ["cpu", "cuda", torch.utils.backend_registration._privateuse1_backend_name]
            if torch.overrides.has_torch_function(tensor_args):
                why_not_sparsity_fast_path = "some Tensor argument has_torch_function"
            elif src.device.type not in _supported_device_type:
                why_not_sparsity_fast_path = f"src device is neither one of {_supported_device_type}"
            elif torch.is_grad_enabled() and any(x.requires_grad for x in tensor_args):
                why_not_sparsity_fast_path = ("grad is enabled and at least one of query or the "
                                              "input/output projection weights or biases requires_grad")

            if (not why_not_sparsity_fast_path) and (src_key_padding_mask is not None):
                convert_to_nested = True
                output = torch._nested_tensor_from_mask(output, src_key_padding_mask.logical_not(), mask_check=False)
                src_key_padding_mask_for_layers = None

        seq_len = torch.nn.modules.transformer._get_seq_len(src, batch_first)
        is_causal = torch.nn.modules.transformer._detect_is_causal_mask(mask, is_causal, seq_len)

        for mod in self.layers:
            output = mod(output, context=context, src_mask=mask, is_causal=is_causal, src_key_padding_mask=src_key_padding_mask_for_layers)

        if convert_to_nested:
            output = output.to_padded_tensor(0., src.size())

        if self.norm is not None:
            output = self.norm(output)

        return output

class TransformerNet(nn.Module):
    def __init__(self,
                 token_dim: int,
                 feedforward_dim: int,
                 nheads: int,
                 num_blocks: int,
                 side_info_dim: int,
                 time_emb_dim: int,
                 dropout: float = 0.0,
                 *,
                 activation: Union[Callable, str] = F.relu,):
        super().__init__()
        self.token_dim = token_dim

        self.input_and_side_projection = nn.Linear(token_dim + side_info_dim, token_dim)
        self.time_projection = nn.Linear(time_emb_dim, token_dim)
        self.output_projection = nn.Linear(token_dim, 1)

        self.blocks = torch.nn.ModuleList([
            # TransformerEncoderWithContextForFeedforward(
            TransformerEncoderLayerWithContextForFeedforward(
                d_model=token_dim,
                nhead=nheads,
                dim_feedforward=feedforward_dim,
                activation=activation,
                dropout=dropout,
                batch_first=True,
            )
            # , num_layers=1)
            for _ in range(num_blocks)
        ])

    def forward(self, input, time_emb, side_info):
        # Concatenate with side info
        out = torch.concat([input, side_info], dim=-1)
        # Project out to token_dim
        out = self.input_and_side_projection(out)

        # Project time embedding to token_dim
        time_emb = self.time_projection(time_emb)

        # Forward through transformer blocks
        for block in self.blocks:
            out = block(out, context=time_emb)

        # Pass through a linear layer to get the output
        out = self.output_projection(out)
        out = out.squeeze(-1)

        return out

class TransformerVelocityNet(nn.Module):
    def __init__(self,
                 dim: int,
                 token_dim: int,
                 emb_featureid_dim: int,
                 emb_mask_dim: int,
                 emb_cond_data_dim: int,
                 transformer_net: nn.Module,
                 time_embedding_net: TimeEmbeddingNet):
        super().__init__()
        self.dim = dim
        self.token_dim = token_dim
        self.emb_featureid_dim = emb_featureid_dim
        self.transformer_net = transformer_net
        self.time_embedding_net = time_embedding_net
        self.emb_mask_dim = emb_mask_dim
        self.emb_cond_data_dim = emb_cond_data_dim

        self.featureid_embed_layer = nn.Embedding(
            num_embeddings=self.dim, embedding_dim=self.emb_featureid_dim
        )
        # torch.nn.init.normal_(self.featureid_embed_layer.weight, std=.02)

        self.mask_embed_layer = nn.Embedding(
            num_embeddings=2, embedding_dim=self.emb_mask_dim,
        )
        # torch.nn.init.normal_(self.mask_embed_layer.weight, std=.02)

        self.mask2_embed_layer = nn.Embedding(
            num_embeddings=2, embedding_dim=self.emb_mask_dim,
        )
        # torch.nn.init.normal_(self.mask2_embed_layer.weight, std=.02)

        self.mask_token = nn.Parameter(torch.zeros(self.token_dim))
        torch.nn.init.normal_(self.mask_token)

    def broadcast_time(self, t, x):
        """Broadcast t."""
        if type(t) is int:
            t = torch.tensor([t], device=x.device).float()
        if t.dim() < 1 or t.shape[0] != x.shape[0]:
            t = t.repeat(x.shape[0])[:, None]
        if t.dim() < 2:
            t = t[:, None]
        return t

    def compute_embeddings(self, t, x, cond, target):
        device = x.device
        # Look-up feature id embeddings
        feature_ids_emb = self.featureid_embed_layer(torch.arange(self.dim).to(device))  # (D,fid_emb)
        feature_ids_emb = feature_ids_emb.unsqueeze(0).expand(x.shape[0], -1, -1)  # (B,D,fid_emb)

        # Compute diffusion/flow time-step embeddings
        t = self.broadcast_time(t, x)
        time_emb = self.time_embedding_net(t) # (B,t_emb)
        time_emb = time_emb.unsqueeze(1).expand(-1, self.dim, -1) # (B,D,t_emb)

        # Look up missingness mask embeddings
        mask_emb = self.mask_embed_layer(cond.long()) # (B,D,mask_emb)
        mask2_emb = self.mask2_embed_layer(target.long()) # (B,D,mask_emb)

        # Repeat the observed dims and replace the missing dims with the mask token
        x_masked = (x*target).unsqueeze(-1).expand(-1, -1, self.token_dim) + self.mask_token.unsqueeze(0).unsqueeze(0)*~target.unsqueeze(-1)

        return x_masked, feature_ids_emb, time_emb, mask_emb, mask2_emb

    def forward(self, t, x, *, args):
        target = args['target']
        x1_cond = args['x1_cond']
        cond = args['cond']

        # Compute embeddings for side information
        x_masked, feature_ids_emb, time_emb, mask_emb, mask2_emb = self.compute_embeddings(t, x, cond, target)

        # Side information
        side_info = torch.concat([x1_cond.unsqueeze(-1).expand(-1, -1, self.emb_cond_data_dim),
                                  feature_ids_emb,
                                  mask_emb,
                                  mask2_emb],
                                 dim=-1) # (B, D, side_emb)

        # Project x to token_dim
        # x = x.unsqueeze(-1).expand(-1, -1, self.token_dim)
        # Compute the diffusion parameters, set them to zero where observed/conditioning
        return self.transformer_net(x_masked, time_emb=time_emb, side_info=side_info)*target
