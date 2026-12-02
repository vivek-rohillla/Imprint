# Imprint

### Adversarial Image Immunization Research Framework

Imprint is a research framework that investigates adversarial image perturbations designed to disrupt unauthorized AI-powered image manipulation. It focuses on modifying image representations in latent diffusion models while keeping perturbations bounded in the original image space.

The project currently implements a Variational Autoencoder (VAE) encoder-based Projected Gradient Descent (PGD) attack inspired by [PhotoGuard](https://arxiv.org/abs/2302.06588).

Its long-term objective is to evaluate the effectiveness, transferability, and robustness of adversarial image immunization across different generative models and common image transformations.

---

## Overview

Latent diffusion models operate in a compressed latent space rather than directly processing full-resolution images.

A typical image-to-image editing pipeline can be represented as:

```
Original Image
     │
     ▼
[ VAE Encoder ]
     │
     ▼
Latent Representation (z)
     │
     ▼
[ Diffusion Model ]
     │
     ▼
Manipulated Image
```

Imprint introduces a bounded adversarial perturbation before the image enters the VAE encoder:

```
Original Image
     │
     ├─── (+) <─── Adversarial Perturbation (δ)
     ▼
Protected Image (x + δ)
     │
     ▼
[ VAE Encoder ]
     │
     ▼
Modified Latent Representation (z' ≈ 0)
     │
     ▼
[ Diffusion Model ]
     │
     ▼
Disrupted / Degraded Editing Output
```

The objective is to influence the latent representation produced by the encoder so that downstream image-editing behavior is disrupted.

> **Note**: The effectiveness of this approach depends on model architecture, preprocessing pipelines, image transformations, and editing configurations. It is an active research direction and not a guarantee against all forms of AI manipulation.

---

## Methodology: VAE Encoder PGD

Imprint implements the VAE encoder attack baseline described in PhotoGuard. The attack optimizes an adversarial perturbation $\delta$ under an $\ell_\infty$ constraint:

$$\min_{\delta} \|\mathcal{E}(x + \delta)\|_2$$

subject to:

$$\|\delta\|_\infty \le \epsilon \quad \text{and} \quad (x + \delta) \in [-1, 1]^d$$

Where:
- $x$ is the original normalized image.
- $\delta$ is the adversarial perturbation.
- $\mathcal{E}$ is the VAE encoder.
- $\epsilon$ is the maximum permitted perturbation budget.

The objective minimizes the $\ell_2$ norm of the encoder's latent distribution mean.

### Implementation Details

#### 1. Optimization Objective
The attack minimizes the norm of the latent mean:

$$\mathcal{L} = \|\mu(x_{\text{adv}})\|_2$$

Here, $\mu$ represents the latent distribution mean returned by:
```python
vae.encode(image).latent_dist.mean
```

#### 2. Optimization Algorithm
The implementation uses gradient-sign descent with a linearly decaying step size:

$$\alpha_t = \alpha_0 - \left(\alpha_0 - \frac{\alpha_0}{100}\right) \frac{t}{T}$$

The adversarial image is updated iteratively using:

$$x_{t+1} = x_t - \alpha_t \cdot \mathrm{sign}\left(\nabla_{x_t}\mathcal{L}\right)$$

#### 3. Projection Constraints
After every update step, the adversarial image is projected into the permitted perturbation range:

$$x - \epsilon \le x_{\text{adv}} \le x + \epsilon$$

The valid normalized pixel range is also enforced:

$$x_{\text{adv}} \in [-1, 1]$$

#### 4. Precision
The implementation supports CUDA automatic mixed precision using FP16 autocast to accelerate gradient computation on compatible GPUs.

---

## Project Structure

```text
Imprint/
├── README.md
└── imprint/
    ├── __init__.py
    └── attacks/
        ├── __init__.py
        └── encoder_pgd.py
```

The package is designed to separate attack implementations from experiment orchestration and evaluation. Additional modules for configurations, benchmarking, robustness testing, and reporting will be introduced as the project develops.

---

## Installation

### Requirements

- Python 3.10+
- PyTorch 2.0+
- Diffusers
- Torchvision
- Pillow
- tqdm

A CUDA-compatible GPU is recommended for practical attack execution.

### Clone the Repository

```bash
git clone https://github.com/vivek-rohillla/Imprint
cd Imprint
```

### Install Dependencies

Install a PyTorch build compatible with your CUDA environment using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Then install the remaining dependencies:

```bash
pip install diffusers torchvision pillow tqdm
```

---

## Usage

The following example demonstrates how to use Imprint with a Stable Diffusion 1.5 image-to-image pipeline:

```python
import torch
from PIL import Image
from torchvision import transforms
from diffusers import StableDiffusionImg2ImgPipeline
from imprint.attacks import EncoderPGDConfig, encoder_pgd

# 1. Device and precision setup
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# 2. Load the model and extract VAE
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=dtype,
).to(device)
pipe.vae.eval()
vae = pipe.vae

# 3. Preprocess the image (RGB tensor in NCHW format normalized to [-1, 1])
preprocess = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

image = Image.open("input.jpg").convert("RGB")
image_tensor = preprocess(image).unsqueeze(0).to(device=device, dtype=dtype)

# 4. Configure the attack
config = EncoderPGDConfig(
    eps=0.06,
    step_size=0.02,
    iterations=1000,
    log_every=100,
    random_start=True,
    autocast_cuda=True,
)

# 5. Generate the protected image
protected_tensor, loss_history = encoder_pgd(
    image_tensor=image_tensor,
    vae=vae,
    config=config,
    show_progress=True,
)

# 6. Save the output
protected_tensor = ((protected_tensor.squeeze(0).float().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)
protected_image = transforms.ToPILImage()(protected_tensor)
protected_image.save("protected.png")
```

---

## Configuration Reference

`EncoderPGDConfig` exposes the following parameters:

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `eps` | `float` | `0.06` | Maximum $\ell_\infty$ perturbation budget |
| `step_size` | `float` | `0.02` | Initial gradient-sign update size |
| `iterations` | `int` | `1000` | Number of optimization iterations |
| `log_every` | `int` | `100` | Loss logging interval |
| `random_start` | `bool` | `True` | Random perturbation initialization |
| `autocast_cuda` | `bool` | `True` | Enable FP16 autocast on CUDA |

The default values correspond to the initial Imprint encoder-attack baseline.

---

## Research and Evaluation

Imprint is intended to be evaluated through controlled experiments rather than relying on individual visual examples. The research framework investigates the following dimensions:

1. **Perturbation and Perceptual Quality**
   - Evaluate the difference between original and protected images using:
     - Mean Squared Error (MSE)
     - Peak Signal-to-Noise Ratio (PSNR)
     - Structural Similarity Index (SSIM)
     - Qualitative visual inspection

2. **Downstream Editing Effectiveness**
   - Compare the behavior of generative image-editing pipelines when provided with:
     - Original images
     - Protected images
   - Experiments maintain consistent prompts, random seeds, generation settings, and preprocessing wherever possible.

3. **Robustness Against Image Transformations**
   - Investigate the effect of common transformations:
     - JPEG compression
     - Image resizing
     - Image cropping
     - Additional post-processing filters

4. **Cross-Model Transferability**
   - Investigate whether perturbations generated using one encoder remain effective when evaluated with different generative models and alternative VAE architectures.

5. **Reproducibility**
   - Each experiment records:
     - Model and VAE identifiers
     - Model revisions
     - Image identifiers
     - Random seeds
     - Attack configurations
     - Software versions
     - Hardware and precision settings
     - Evaluation metrics

---

## Development Roadmap

- [x] Implement VAE encoder PGD baseline.
- [x] Add configurable attack hyperparameters.
- [x] Add input validation and perturbation constraints.
- [x] Support CUDA mixed precision.
- [ ] Verify implementation against the official PhotoGuard implementation.
- [ ] Develop a standalone experiment runner.
- [ ] Build a benchmark containing 20 diverse photographs.
- [ ] Evaluate JPEG compression robustness.
- [ ] Evaluate resizing and cropping robustness.
- [ ] Benchmark downstream editing effectiveness.
- [ ] Investigate cross-model transferability.
- [ ] Generate consolidated experiment reports.
- [ ] Develop a command-line interface.
- [ ] Investigate end-to-end diffusion attack formulations.
- [ ] Explore an application for practical image protection and evaluation.

---

## References

- Salman, H., Khaddache, A., Leclerc, G., Ilyas, A., & Madry, A. (2023). *Raising the Cost of Malicious AI-Powered Image Editing*. International Conference on Machine Learning (ICML). [[Research Paper — arXiv:2302.06588](https://arxiv.org/abs/2302.06588)]
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). [[Research Paper — arXiv:2112.10752](https://arxiv.org/abs/2112.10752)]
- PhotoGuard — Official Research Implementation. [[GitHub Repository](https://github.com/MadryLab/photoguard)]

---

## Disclaimer

Imprint is an experimental research project intended for studying defensive image protection techniques.

Adversarial perturbations do not guarantee immunity against image manipulation. Their effectiveness may degrade under image transformations, model changes, preprocessing differences, or alternative editing pipelines. The project does not claim universal protection against generative AI systems.

---

## License

No open-source license has been selected yet. Until a license is added to this repository, the project remains subject to default copyright restrictions.
