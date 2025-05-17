import math

import torch
import torch.nn.functional as F
import torch.nn as nn

from .neural_nets import TimeEmbeddingNet

#
# Adapted from / Based on Tashiro et al (2021)
#

class TashiroTransformerNet(nn.Module):
    """
    Adapted version of the Transformer used for time-series imputation in Tashiro et al (2021).
    """
    def __init__(self,
                 channels: int,
                 emb_time_dim: int,
                 target_dim: int,
                 feature_id_emb_dim: int,
                 embedding_dim: int,
                 nheads: int,
                 layers: int,
                 is_linear: bool,
                 *,
                 dropout: float = 0.1,
                 time_embedding_net: TimeEmbeddingNet):
        super().__init__()
        self.channels = channels

        self.emb_time_dim = emb_time_dim
        self.emb_total_dim = self.emb_time_dim + feature_id_emb_dim
        self.emb_total_dim += 1  # for conditional mask

        self.target_dim = target_dim
        # Embedding feature ids
        self.featureid_embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=feature_id_emb_dim
        )

        # Embedding diffusion timestep
        self.time_embedding_net = time_embedding_net

        inputdim = 2
        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)

        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    side_dim=self.emb_total_dim,
                    channels=self.channels,
                    diffusion_embedding_dim=embedding_dim,
                    nheads=nheads,
                    is_linear=is_linear,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

    def timeseries_timestep_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(pos.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(pos.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def get_side_info(self, observed_timepoint, cond_mask):
        B, K, L = cond_mask.shape

        time_embed = self.timeseries_timestep_embedding(observed_timepoint, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.featureid_embed_layer(
            torch.arange(self.target_dim).to(observed_timepoint.device)
        )  # (K,emb)
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)

        side_mask = cond_mask.unsqueeze(1)  # (B,1,K,L)
        side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def broadcast_time(self, t, x):
        """Broadcast t."""
        if type(t) is int:
            t = torch.tensor([t], device=x.device).float()
        if t.dim() < 1 or t.shape[0] != x.shape[0]:
            t = t.repeat(x.shape[0])[:, None]
        if t.dim() < 2:
            t = t[:, None]
        return t

    def forward_network(self, x, cond_info, diffusion_step):
        B, inputdim, K, L = x.shape

        x = x.reshape(B, inputdim, K * L)
        x = self.input_projection(x)
        x = F.relu(x)
        x = x.reshape(B, self.channels, K, L)

        diffusion_timestep_emb = self.time_embedding_net(self.broadcast_time(diffusion_step, x))

        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, cond_info, diffusion_timestep_emb)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, self.channels, K * L)
        x = self.output_projection1(x)  # (B,channel,K*L)
        x = F.relu(x)
        x = self.output_projection2(x)  # (B,1,K*L)
        x = x.reshape(B, K, L)
        return x

    def forward(self, t, x, *, args):
        target_mask = args['target_mask']
        x1_cond = args['x1_cond']
        cond_mask = args['cond_mask']

        x = x.permute(0, 2, 1)
        target_mask = target_mask.permute(0, 2, 1) # (B, K, L)
        cond_mask = cond_mask.permute(0, 2, 1) # (B, K, L)
        x1_cond = x1_cond.permute(0, 2, 1) # (B, K, L)

        # Get time-series length
        L = x.shape[-1]
        observed_timesteps = torch.arange(L, device=x.device, dtype=float).unsqueeze(0).expand(x.shape[0], L) # (B, L)

        # Get side-info (time-series timestep, feature id, conditional mask)
        side_info = self.get_side_info(observed_timesteps, cond_mask)

        # Create input to network:
        x = torch.cat([x.unsqueeze(1), x1_cond.unsqueeze(1)], dim=1) # (B, 2, K, L)

        # Forward through the network
        x = self.forward_network(x, side_info, t)
        x = x*target_mask
        x = x.permute(0, 2, 1)

        return x

class ResidualBlock(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads, *, is_linear=False, dropout=0.1):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

        self.is_linear = is_linear
        if is_linear:
            self.time_layer = get_linear_trans(heads=nheads,layers=1,channels=channels, dropout=dropout)
            self.feature_layer = get_linear_trans(heads=nheads,layers=1,channels=channels, dropout=dropout)
        else:
            self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels, dropout=dropout)
            self.feature_layer = get_torch_trans(heads=nheads, layers=1, channels=channels, dropout=dropout)


    def forward_time(self, y, base_shape):
        B, channel, K, L = base_shape
        if L == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3).reshape(B * K, channel, L)

        if self.is_linear:
            y = self.time_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y


    def forward_feature(self, y, base_shape):
        B, channel, K, L = base_shape
        if K == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
        if self.is_linear:
            y = self.feature_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.feature_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
        return y

    def forward(self, x, cond_info, diffusion_emb):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)

        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)  # (B,channel,1)
        y = x + diffusion_emb

        y = self.forward_time(y, base_shape)
        y = self.forward_feature(y, base_shape)  # (B,channel,K*L)
        y = self.mid_projection(y)  # (B,2*channel,K*L)

        _, cond_dim, _, _ = cond_info.shape
        cond_info = cond_info.reshape(B, cond_dim, K * L)
        cond_info = self.cond_projection(cond_info)  # (B,2*channel,K*L)
        y = y + cond_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)  # (B,channel,K*L)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)
        return (x + residual) / math.sqrt(2.0), skip

def get_torch_trans(heads=8, layers=1, channels=64, *, dropout=0.1):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu", dropout=dropout,
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers)

def get_linear_trans(heads=8,layers=1,channels=64,localheads=0,localwindow=0):

  return LinearAttentionTransformer(
        dim = channels,
        depth = layers,
        heads = heads,
        max_seq_len = 256,
        n_local_attn_heads = 0,
        local_attn_window_size = 0,
    )

def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer
