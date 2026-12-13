# Feature-Level Fourier Amplitude Modulation to Reduce Domain-Specific Spectral Bias for Cross-Domain Polyp Segmentation

Haesung Oh, Mohd Asyraf Zulkifley, and Jaesung Lee

**Journal of Imaging Informatics in Medicine (2026)** · [Paper / DOI](https://doi.org/10.1007/s10278-026-02480-3)

## Architecture

The method addresses cross-domain polyp segmentation using feature-level Fourier amplitude modulation. Bandwise Spectral Modulation (BSM) adjusts encoder features in the frequency domain while preserving phase, and Directional Edge Refinement (DER) uses auxiliary luminance features to reinforce boundary detail.

![Proposed model architecture](architecture-000.png)

*Figure 3 from Oh et al., Journal of Imaging Informatics in Medicine (2026).*

## Model code

The model architecture is provided in `model.py`. The default constructor does not load pretrained encoder weights or a trained segmentation checkpoint. Dataset files, training and evaluation scripts, and trained weights are not included in this repository.

The model was smoke-tested with Python 3.10, PyTorch 2.6.0, torchvision 0.21.0 and timm 1.0.22. For example:

```python
import torch
from model import CI_v2_boundary_v2_rb2_gb0_FiLM_ch_nominus_ncdee_bdscm_r32 as Model

model = Model().eval()  # Random weights unless a trained checkpoint is loaded.
with torch.inference_mode():
    logits = model(torch.zeros(1, 3, 128, 128))
print(logits.shape)  # torch.Size([1, 1, 128, 128])
```

## Results

Test results from Table 1 of the paper. Kvasir and ClinicDB are seen domains; CVC-300, ColonDB and ETIS are unseen domains.

| Dataset | Domain | Dice | IoU |
|---|---|---:|---:|
| Kvasir | Seen | 0.930 | 0.878 |
| ClinicDB | Seen | 0.938 | 0.891 |
| CVC-300 | Unseen | 0.891 | 0.823 |
| ColonDB | Unseen | 0.805 | 0.730 |
| ETIS | Unseen | 0.830 | 0.752 |

## Citation

```bibtex
@article{oh2026featurefourier,
  title   = {Feature-Level Fourier Amplitude Modulation to Reduce Domain-Specific Spectral Bias for Cross-Domain Polyp Segmentation},
  author  = {Oh, Haesung and Zulkifley, Mohd Asyraf and Lee, Jaesung},
  journal = {Journal of Imaging Informatics in Medicine},
  year    = {2026},
  doi     = {10.1007/s10278-026-02480-3}
}
```
