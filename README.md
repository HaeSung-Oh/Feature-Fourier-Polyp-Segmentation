# Feature-Level Fourier Amplitude Modulation to Reduce Domain-Specific Spectral Bias for Cross-Domain Polyp Segmentation

Haesung Oh, Mohd Asyraf Zulkifley, and Jaesung Lee

**Journal of Imaging Informatics in Medicine (2026)** · [Paper / DOI](https://doi.org/10.1007/s10278-026-02480-3)

## Architecture

The method addresses cross-domain polyp segmentation using feature-level Fourier amplitude modulation. Bandwise Spectral Modulation (BSM) adjusts encoder features in the frequency domain while preserving phase, and Directional Edge Refinement (DER) uses auxiliary luminance features to reinforce boundary detail.

![Proposed model architecture](architecture-000.png)

*Figure 3 from Oh et al., Journal of Imaging Informatics in Medicine (2026).*

## Code and data

- `model.py`: model architecture (`Model`).
- `dataset.py`: image/mask loading and training augmentation.
- `train.py`: training and separate validation; selects the best validation-Dice checkpoint.
- `test.py`: evaluation of an explicitly supplied checkpoint on a held-out dataset.
- `utils.py`: losses, metrics, and training/validation helpers.
- `requirements.txt`: reference environment dependencies.

Datasets, pretrained PVTv2 encoder weights, and trained segmentation weights are not included. These scripts are refactored from the research notebook: the training script does not monitor test datasets during training. Full paper-result reproduction has not yet been verified.

## Usage

Use Python 3.10 and install the dependencies in `requirements.txt`, selecting the appropriate PyTorch build for your device. The code expects paired image and mask files with matching stems:

```text
DATA_ROOT/
  TrainDataset/images/    TrainDataset/masks/
  ValidDataset/images/    ValidDataset/masks/
  TestDataset/DATASET/images/    TestDataset/DATASET/masks/
```

For training, supply a **new** output directory and paths to the PVTv2-B2 and PVTv2-B0 pretrained encoder weights:

```bash
python train.py --data-root DATA_ROOT --output-dir RUN_DIR --rgb-weights PVT_B2.pth --gray-weights PVT_B0.pth
```

If encoder weights are omitted, the corresponding encoder is randomly initialized. Training writes the best validation-Dice checkpoint to `RUN_DIR/best_val.pth`; the test dataset is not read by the training script. To evaluate a selected checkpoint:

```bash
python test.py --images DATA_ROOT/TestDataset/DATASET/images --masks DATA_ROOT/TestDataset/DATASET/masks --checkpoint RUN_DIR/best_val.pth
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
