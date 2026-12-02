"""PhotoGuard-style VAE encoder PGD attack.

This module implements the encoder-attack baseline used in Imprint.
It minimizes the L2 norm of the VAE encoder's latent mean while keeping
the adversarial image inside an L-infinity epsilon-ball around the input.

Input tensors are expected in NCHW format and normalized to [-1, 1].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor
from tqdm.auto import tqdm


@dataclass(frozen=True)
class EncoderPGDConfig:
    """Hyperparameters for the encoder PGD attack."""

    eps: float = 0.06
    step_size: float = 0.02
    iterations: int = 1000
    log_every: int = 100
    random_start: bool = True
    autocast_cuda: bool = True

    def validate(self) -> None:
        if self.eps < 0:
            raise ValueError("eps must be non-negative.")
        if self.step_size <= 0:
            raise ValueError("step_size must be positive.")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive.")
        if self.log_every <= 0:
            raise ValueError("log_every must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def encoder_pgd(
    image_tensor: Tensor,
    vae: torch.nn.Module,
    config: EncoderPGDConfig | None = None,
    *,
    show_progress: bool = True,
) -> tuple[Tensor, list[dict[str, float | int]]]:
    """Generate an adversarial image using VAE encoder PGD.

    Args:
        image_tensor: NCHW tensor normalized to [-1, 1].
        vae: A loaded Diffusers VAE (for example, ``pipe.vae``).
        config: Attack hyperparameters. Defaults match the Imprint baseline.
        show_progress: Whether to display a tqdm progress bar.

    Returns:
        A tuple ``(adversarial_tensor, loss_history)``. The tensor is detached.
        Loss history contains one record per ``log_every`` iterations.

    Notes:
        The objective is ``||vae.encode(x).latent_dist.mean||_2``.
        The update is gradient-sign descent with a linearly decaying step size.
        Projection enforces both the L-infinity epsilon constraint and [-1, 1]
        pixel bounds after every update.
    """
    cfg = config or EncoderPGDConfig()
    cfg.validate()

    if not isinstance(image_tensor, Tensor):
        raise TypeError("image_tensor must be a torch.Tensor.")
    if image_tensor.ndim != 4:
        raise ValueError("image_tensor must have NCHW shape.")
    if not image_tensor.is_floating_point():
        raise TypeError("image_tensor must have a floating-point dtype.")
    if image_tensor.numel() == 0:
        raise ValueError("image_tensor cannot be empty.")
    if not torch.isfinite(image_tensor).all():
        raise ValueError("image_tensor contains non-finite values.")

    image_min = float(image_tensor.detach().min())
    image_max = float(image_tensor.detach().max())
    if image_min < -1.0001 or image_max > 1.0001:
        raise ValueError(
            "Expected image_tensor values in [-1, 1]; "
            f"received range [{image_min:.4f}, {image_max:.4f}]."
        )

    original = image_tensor.detach()
    if cfg.random_start:
        x_adv = (
            original
            + torch.empty_like(original).uniform_(-cfg.eps, cfg.eps)
        ).clamp(-1.0, 1.0)
    else:
        x_adv = original.clone()

    history: list[dict[str, float | int]] = []
    iterator = range(cfg.iterations)
    if show_progress:
        iterator = tqdm(iterator, desc="Encoder PGD")

    use_cuda_autocast = cfg.autocast_cuda and x_adv.device.type == "cuda"

    for step in iterator:
        x_adv = x_adv.detach().requires_grad_(True)

        if use_cuda_autocast:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                latent_mean = vae.encode(x_adv).latent_dist.mean
                loss = latent_mean.norm()
        else:
            latent_mean = vae.encode(x_adv).latent_dist.mean
            loss = latent_mean.norm()

        gradient, = torch.autograd.grad(loss, x_adv)

        # Same linear decay schedule as the cleaned notebook.
        actual_step = cfg.step_size - (
            cfg.step_size - cfg.step_size / 100
        ) * step / cfg.iterations

        with torch.no_grad():
            x_adv = x_adv - actual_step * gradient.sign()
            x_adv = torch.maximum(
                torch.minimum(x_adv, original + cfg.eps),
                original - cfg.eps,
            )
            x_adv = x_adv.clamp(-1.0, 1.0)

        if (step + 1) % cfg.log_every == 0 or step == cfg.iterations - 1:
            loss_value = float(loss.detach().float().cpu())
            history.append({"step": step + 1, "loss": loss_value})
            if show_progress:
                tqdm.write(
                    f"Step {step + 1}/{cfg.iterations} | "
                    f"latent norm: {loss_value:.6f}"
                )

    return x_adv.detach(), history
