import torch

class MaskGeneratorBase:
    def __call__(self, M, **kwargs):
        raise NotImplementedError()

class UniformRandomMaskGenerator(MaskGeneratorBase):
    def __init__(self, target_probability):
        self.miss_probability = target_probability

    def __call__(self, M, **kwargs):
        shape = M.shape

        if self.miss_probability is not None:
            B = torch.rand(M.shape, device=M.device) < self.miss_probability
        else:
            miss_probability = torch.rand(M.shape[0], device=M.device)
            B = torch.rand(M.shape, device=M.device) < miss_probability.reshape(-1, *([1]*(len(shape)-1)))

        target = B & M
        cond = torch.logical_xor(M, target)

        return target, cond


class HistoricalMaskGenerator(MaskGeneratorBase):
    def __init__(self, strategy, mix_probability=0.5):
        self.strategy = strategy
        self.mix_probability = mix_probability

    def __call__(self, M, hist_pattern_mask=None):
        if hist_pattern_mask is None:
            hist_pattern_mask = M
        if self.strategy == "mix":
            rand_mask, _ = UniformRandomMaskGenerator(None)(M)

        # target_mask = M.clone()
        # for i in range(len(target_mask)):
        #     mask_choice = torch.rand(1, device=M.device).item()
        #     if self.strategy == "mix" and mask_choice > self.mix_probability:
        #         target_mask[i] = rand_mask[i]
        #     else:  # draw another sample for histmask (i-1 corresponds to another sample, since the batches are randomised)
        #         target_mask[i] = target_mask[i] * hist_pattern_mask[i - 1]

        target_mask = M.clone()
        if self.strategy == "mix":
            mask_choice = torch.rand(M.shape[0], device=M.device)
            rand_flag = mask_choice > self.mix_probability
            target_mask[rand_flag] = rand_mask[rand_flag]
            # draw another sample for histmask (i-1 corresponds to another sample, since the batches are randomised)
            target_mask[~rand_flag] = target_mask[~rand_flag] * torch.roll(hist_pattern_mask, 1, dims=0)[~rand_flag]
        else:
            # draw another sample for histmask (i-1 corresponds to another sample, since the batches are randomised)
            target_mask = target_mask * torch.roll(hist_pattern_mask, 1, dims=0)

        target = (target_mask & M).to(torch.bool)
        cond = torch.logical_xor(M, target)

        # assert torch.all((target | cond) == M)
        # assert not torch.all((target | cond))

        return target, cond
