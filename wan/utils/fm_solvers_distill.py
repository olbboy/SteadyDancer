"""Few-step sampler for step-distilled Wan 2.1 weights (LightX2V).

Reproduces ``WanStepDistillScheduler`` from ModelTC/lightx2v: shifted flow-matching sigmas
picked at evenly spaced training timesteps (1000, 750, 500, 250 for four steps), followed
by deterministic Euler updates ``x <- x + (sigma_next - sigma) * v`` and a final jump to
``sigma = 0``. The ``step`` signature matches the diffusers-style schedulers in this package.
"""
import torch

__all__ = ["FlowStepDistillScheduler"]


class FlowStepDistillScheduler:

    def __init__(self, sampling_steps=4, shift=5.0, device="cpu", num_train_timesteps=1000):
        n = num_train_timesteps
        sigmas = torch.linspace(1.0, 0.0, n + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        step_list = [round(n - i * n / sampling_steps) for i in range(sampling_steps)]
        index = [n - x for x in step_list]
        self.sigmas = sigmas[index]
        self.timesteps = (self.sigmas * n).to(device)
        self._step_index = 0

    def step(self, model_output, timestep, sample, return_dict=False, generator=None):
        i = self._step_index
        sigma = self.sigmas[i].item()
        sigma_next = self.sigmas[i + 1].item() if i + 1 < len(self.sigmas) else 0.0
        out = sample.float() + (sigma_next - sigma) * model_output.float()
        self._step_index += 1
        return (out.to(sample.dtype),)
