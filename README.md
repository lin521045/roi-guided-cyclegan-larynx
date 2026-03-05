# ROI-Guided CycleGAN for Laryngeal WLI->NBI Translation

This repository is a research-oriented fork of `pytorch-CycleGAN-and-pix2pix`, adapted for laryngeal endoscopy image translation with ROI guidance.

## What is changed in this fork

Compared with upstream CycleGAN, this codebase adds lesion-mask-aware training support:

- ROI mask loading in unpaired dataset (`data/unaligned_dataset.py`)
- ROI mask passed through the model input pipeline (`models/cycle_gan_model.py`)
- ROI-weighted cycle consistency loss for `A -> B -> A`
- Utility scripts for dataset preparation, evaluation, plotting, and reader-study analysis (folder `画图+算值`)

## Core idea

Standard CycleGAN optimizes cycle consistency loss uniformly across all pixels. In medical images, lesion regions are more important than background.

This fork introduces a mask-weighted cycle loss:

- pixel loss: `|rec_A - real_A|`
- weighted loss: `pixel_loss * (1 + lambda_roi * mask)`

where `mask in [0, 1]`, and lesion pixels have larger weights when `lambda_roi > 0`.

## Important note

In current code, `lambda_roi` is hardcoded in:

- `models/cycle_gan_model.py`

Default is:

```python
lambda_roi = 0.0
```

Set it to a positive value (for example `10.0`) before training to enable ROI emphasis.

## Project structure (key files)

- `data/unaligned_dataset.py`: load `A`, `B`, and `A_mask`
- `models/cycle_gan_model.py`: apply ROI-weighted cycle loss
- `train.py`: model training
- `test.py`: inference and html result export
- `environment.yml`: conda environment
- `画图+算值/calculate_metrics.py`: SSIM / PSNR / ROI-SSIM evaluation
- `画图+算值/生成jpg和mask文件夹.py`: convert annotations to images + masks

## Dataset layout

Expected unpaired dataset layout under `--dataroot`:

```text
datasets/larynx_project/
  trainA/        # WLI images
  trainA_mask/   # masks for trainA
  trainB/        # NBI images
  testA/
  testA_mask/
  testB/
```

Mask naming follows logic in `unaligned_dataset.py`:

- `xxx_WLI.jpg -> xxx_WLI_mask.png`
- fallback: `xxx.jpg -> xxx_mask.png`
- if mask missing, a full-white mask is used

## Environment

```bash
conda env create -f environment.yml
conda activate pytorch-img2img
```

## Training example

```bash
python train.py \
  --dataroot ./datasets/larynx_project \
  --name larynx_roi_cyclegan \
  --model cycle_gan \
  --dataset_mode unaligned \
  --preprocess none
```

## Testing example

```bash
python test.py \
  --dataroot ./datasets/larynx_project \
  --name larynx_roi_cyclegan \
  --model cycle_gan \
  --phase test \
  --num_test 9999
```

Results are saved to:

- `./results/<name>/<phase>_<epoch>/`

## Evaluation

Use scripts under `画图+算值/`, especially:

- `calculate_metrics.py` for global SSIM / reconstruction SSIM / PSNR / ROI-SSIM

Before running, update hardcoded paths inside those scripts to your local dataset/result directories.

## Baseline reference

The original framework is from:

- Jun-Yan Zhu et al., CycleGAN and pix2pix in PyTorch
- Upstream repo: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix

## License

This fork follows the upstream license (see `LICENSE`).

## Citation

If you use this code in academic work, please cite:

1. CycleGAN (ICCV 2017)
2. pix2pix (CVPR 2017)
3. Your own ROI-guided extension paper/preprint (if available)
