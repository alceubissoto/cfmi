from typing import Callable, List, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {
    'relu': F.relu,
    'leaky_relu': F.leaky_relu,
    'tanh': torch.tanh,
    'sigmoid': F.sigmoid,
    'selu': F.selu,
    'elu': F.elu,
    'softplus': F.softplus,
    'silu': F.silu,
    'gelu': F.gelu,
}


class FullyConnectedNetwork(nn.Module):
    """
    Fully-connected neural network

    Args:
        layer_dims: Dimensions of the model.
        activation: Callable activation function.
    """
    def __init__(self, layer_dims: List[int],
                 *,
                 activation: Union[Callable, str] = F.relu):
        super().__init__()

        self.layer_dims = layer_dims
        if isinstance(activation, Callable):
            self.activation = activation
        elif isinstance(activation, str):
            self.activation = ACTIVATIONS[activation]
        else:
            raise NotImplementedError()

        # Create the linear layers
        linear_layers = []
        for i in range(len(layer_dims)-1):
            linear_layers.append(nn.Linear(layer_dims[i], layer_dims[i+1]))
        # Create the neural model
        self.linear_layers = nn.ModuleList(linear_layers)

    @property
    def input_dim(self):
        return self.layer_dims[0]

    def forward(self, inputs: torch.Tensor):
        out = inputs
        for l, layer in enumerate(self.linear_layers):
            out = layer(out)
            # No activation after final linear layer
            if l < len(self.linear_layers)-1:
                out = self.activation(out)

        return out


class ResidualBlock(nn.Module):
    """A general-purpose residual block. Works only with 1-dim inputs."""

    def __init__(
        self,
        features: int,
        *,
        activation: Callable = F.relu,
        dropout_probability: float = 0.0,
        use_batch_norm: bool = False,
        use_layer_norm: bool = False
    ):
        super().__init__()
        self.activation = activation
        assert not (use_batch_norm and use_layer_norm), \
            'Cannot use both batch and layer normalization.'

        self.linear_layers = nn.ModuleList(
            [nn.Linear(features, features) for _ in range(2)]
        )
        self.dropout = nn.Dropout(p=dropout_probability)
        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.batch_norm = nn.BatchNorm1d(features)
        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(features)

    def forward(self, inputs: torch.Tensor):
        input_shape = inputs.shape
        temps = self.linear_layers[0](inputs)
        if hasattr(self, 'use_batch_norm') and self.use_batch_norm:
            # Make sure dimension is 2d
            temps = torch.reshape(temps, (-1, temps.shape[-1]))
            temps = self.batch_norm(temps)
            temps = torch.reshape(temps, input_shape[:-1]+(temps.shape[-1],))
        if hasattr(self, 'use_layer_norm') and self.use_layer_norm:
            # Make sure dimension is 2d
            temps = torch.reshape(temps, (-1, temps.shape[-1]))
            temps = self.layer_norm(temps)
            temps = torch.reshape(temps, input_shape[:-1]+(temps.shape[-1],))
        temps = self.activation(temps)
        temps = self.dropout(temps)
        temps = self.linear_layers[1](temps)
        return inputs + temps


class ResidualFCNetwork(nn.Module):
    """
    Residual fully-connected neural network.

    Args:
        input_dim:              The dimensionality of the inputs.
        output_dim:             The dimensionality of the outputs.
        num_residual_blocks:    The number of full residual blocks in the model.
        residual_block_dim:     The residual block dimensionality.
        activation:             Callable activation function.
        dropout_probability:    Dropout probability in residual blocks.
        use_batch_norm:         Whether to use batch-norm in resblocks or not.
    """
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 num_residual_blocks: int,
                 residual_block_dim: int,
                 *,
                 activation: Union[Callable, str] = F.relu,
                 dropout_probability: float = 0.0,
                 use_batch_norm: bool = False,
                 use_layer_norm: bool = False,
                 ):
        super().__init__()

        self.input_dims = input_dim
        self.output_dim = output_dim
        self.num_residual_blocks = num_residual_blocks
        self.residual_block_dim = residual_block_dim
        if isinstance(activation, Callable):
            self.activation = activation
        elif isinstance(activation, str):
            self.activation = ACTIVATIONS[activation]
        else:
            raise NotImplementedError()
        self.dropout_probability = dropout_probability

        # Add initial layer
        self.initial_layer = nn.Linear(input_dim, residual_block_dim)

        # Create residual blocks
        blocks = [ResidualBlock(residual_block_dim,
                                activation=self.activation,
                                dropout_probability=self.dropout_probability,
                                use_batch_norm=use_batch_norm,
                                use_layer_norm=use_layer_norm)
                  for _ in range(num_residual_blocks)]
        self.blocks = nn.ModuleList(blocks)

        # Add final layer
        self.final_layer = nn.Linear(residual_block_dim, output_dim)

    @property
    def input_dim(self):
        return self.input_dims

    def forward(self, inputs: torch.Tensor):
        out = self.initial_layer(inputs)
        out = self.activation(out)
        for block in self.blocks:
            out = block(out)
            out = self.activation(out)
        return self.final_layer(out)

class TimeEmbeddingNet(nn.Module):
    def __init__(self,
                 embedding_dim: int,
                 projection_dim: int = None,
                 frequency_multiplier: int = None, # Use for CFM where time is between 0 and 1, to make it equivalent to the embeddings we get in diffusion models where time is between 0 and num_diffusion_steps
                 ):
        super().__init__()
        self.embedding_dim = embedding_dim
        if projection_dim is None:
            projection_dim = embedding_dim
        self.frequency_multiplier = frequency_multiplier

        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, t):
        x = self.embed_time(t)
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def embed_time(self, t):
        dim = self.embedding_dim/2
        frequencies = (10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)).to(t.device)  # (1,dim)
        table = t * frequencies  # (T,dim)
        if self.frequency_multiplier is not None:
            table = table * (self.frequency_multiplier-1)
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)  # (T,dim*2)
        return table

class VelocityNet(nn.Module):
    def __init__(self,
                 net: nn.Module,
                 time_embedding_net: TimeEmbeddingNet = None,
                 use_cond_mask_in_conditional_set: bool = True,
                 use_target_mask_in_conditional_set: bool = False,
                 cond_on_target: bool = False,):
        super().__init__()
        self.net = net
        self.time_embedding_net = time_embedding_net
        self.use_cond_mask_in_conditional_set = use_cond_mask_in_conditional_set
        self.use_target_mask_in_conditional_set = use_target_mask_in_conditional_set
        self.cond_on_target = cond_on_target

        if self.cond_on_target:
            # Assume target is 1D
            self.target_standardisation_layer = torch.nn.Linear(1, 1)

    def broadcast_time(self, t, x):
        """Broadcast t."""
        if type(t) is int:
            t = torch.tensor([t], device=x.device).float()
        if t.dim() < 1 or t.shape[0] != x.shape[0]:
            t = t.repeat(x.shape[0])[:, None]
        if t.dim() < 2:
            t = t[:, None]
        return t

    def forward(self, t, x, *, args):
        target_mask = args['target_mask']
        x1_cond = args['x1_cond']
        cond_mask = args['cond_mask']

        # Embed time
        t = self.broadcast_time(t, x)
        if self.time_embedding_net is not None:
            t = self.time_embedding_net(t)

        x = [t, x, x1_cond]
        if self.use_cond_mask_in_conditional_set:
            x = x + [cond_mask]
        if self.use_target_mask_in_conditional_set:
            x = x + [target_mask]

        if self.cond_on_target:
            y = args['y_cond'][..., None]
            y = self.target_standardisation_layer(y)
            x = x + [y]
        else:
            assert 'y_cond' not in args, 'y_cond should not be in args'

        x = torch.cat(x, dim=-1)

        return self.net(x)*target_mask
