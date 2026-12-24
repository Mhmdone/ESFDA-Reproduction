# :page_facing_up: Progressive Pseudo-labels Enhancement for Source-Free Domain Adaptation Medical Image Segmentation

<p align="center"><img src="figures/overview.png" width="90%"></p>

## RIGA+ reproduction

This reconstruction follows [Zhou et al. (2025)](https://doi.org/10.1016/j.bspc.2025.108053),
Algorithm 1 and Table 1. The released generation and adaptation scripts were placeholders.
The assumptions below affect reproducibility.

Use Python 3.10+ and a CUDA-enabled PyTorch 2.4+ environment for GPU runs. Install
`requirements-adaptation.txt` for these scripts. The original `requirements.txt`
describes the legacy environment for other utilities.

Use the [RIGA+](https://zenodo.org/records/6325549) directory containing the CSVs,
`RIGA/` and `RIGA-mask/`. Train the [ProSFDA](https://github.com/ShishuaiHu/ProSFDA)
source UNet on the 195 BinRushed and 95 Magrabia images using annotator 1.
Set SOURCE to its `model_final.model` containing `model_state_dict`.
The [authors' validation weights](https://drive.google.com/file/d/1XOjpNu_SO40vKy820OYRpe5ZVgUtNubD/view?usp=drive_link)
are for evaluating already adapted models.

### Run from the repository root

```bash
python -m pip install -r requirements-adaptation.txt
ROOT=/path/to/RIGAPlus
SOURCE=/path/to/source_run/model_final.model
OUT=/kaggle/working/esfda
python generate_pseudo.py --root "$ROOT" --source "$SOURCE" --output "$OUT"
python Train_target.py --root "$ROOT" --source "$SOURCE" --output "$OUT"
python evaluate_target.py --root "$ROOT" --source "$SOURCE" --output "$OUT"
```

All commands default to BASE1, BASE2 and BASE3. Append `--domains BASE2` to each
command to run only BASE2. Each domain starts from the same source checkpoint.
Set `--workers 0` for single-process loading. Each command accepts `--help`.

1. Generation reads only the 227/238/252 unlabeled images. Each domain's
   `afec/` contains a manifest, generation parameters and TIFF masks
   (background 0, rim 255, cup 128). Check ADI values, selected branches and
   empty cups in `pseudo.csv`. Use a fresh output directory to regenerate.
2. Training checks the source fingerprint and manifest. Default settings are
   512 x 512, batch 16, 100 epochs, SGD with Nesterov momentum 0.99, initial LR
   0.001 and polynomial decay with power 0.9. CUDA uses mixed precision unless
   `--fp32` is set. Both views contribute to one optimizer update.
   Use `--resume` with the same options and retained outputs to continue from
   `latest.model` or skip completed domains. Final files are `model.model`
   and `training.csv` in each domain directory.
3. Evaluation combines the labeled train and test CSVs for each domain
   (173/148/133 images, annotator 1) only after adaptation. It writes
   `per_image.csv` per domain and a comparison CSV with per-image Dice means,
   sample standard deviations, Table 1 differences and gains over your own
   source in percentage points. Keep these labels out of model selection.

### Interpretation of underspecified steps

- Eqs. 1-4. Use the last decoder features and area-pool sigmoid cup probability
  and per-image min-max normalized binary entropy to their resolution. Decode
  the first enhanced map with the frozen head. ADI uses binary cup masks
  scaled to 0 and 255. The paper gives two gates without a precise rule for
  mapping KDE curves to them. We use the target ADI Gaussian KDE mode
  (Scott bandwidth). A mode at or below the midpoint 1.8 selects 3.0 for
  small shifts, otherwise 0.6. Override with `--gate`. An image above the
  selected gate uses Eq. 3, otherwise Eq. 4 with `--balance 0.5`.
- Eqs. 5-7. Background pixels have cup probability below 0.5 and normalized
  entropy at most `--entropy-cutoff 0.5`. The foreground seed sums the OC
  transposed-convolution kernel over spatial axes. Compare Lloyd clustering
  from those anchors and one K-means++ restart by squared error. The cluster
  with higher mean cup probability identifies OC. Degenerate cases fall back
  to thresholding. Upsample by nearest neighbor and constrain OC to the
  source disc (section 4.4).
- Eqs. 8-10. Use the repository's embedding head on the bottleneck, initialized
  with seed 42 when absent. Sample up to 128 pixels per image without replacement,
  weighted by inverse frequency across background, rim and cup. Exclude self
  and average over anchors with both positives and negatives. Each positive
  competes with all negatives at temperature 0.1. Adjust `--anchors` and
  `--temperature` as needed. Views have equal weight.
- Eqs. 11-15. Eq. 12 as printed sums centered distances to zero. Follow the
  released RIGA loader's radial standard deviation divided by the square root
  of the boundary count. Ignore undefined shape weights. Apply S/E separately
  to OD and OC Dice and smoothness losses on both aligned views. The second
  view uses random gain and Gaussian noise. Total loss is CPCL + 0.1 FACL
  (`--eta`). Table 1 is the reference because Table 3 appears to swap the
  final BASE2 and Drishti-GS columns.
