# Concept Bottleneck Models in the Wild: Assessing Interpretability under Image Corruptions

Paper on **[arXiv](https://arxiv.org/abs/2611.40767)**.

**Accepted at the Trustworthy AI for Good and the Self-Evolving Diversity-Driven Search for Robust AI Systems workshops, NeurIPS 2026.**

Authors: Kexin Zhang, Katharina Prasse, Mishal Fatima, Margret Keuper

## Overview

Concept Bottleneck Models (CBMs) route every prediction through named, human-auditable
concepts, but they are mostly evaluated on clean benchmark images. We analyze how ten image
corruptions that mimic real sensor failures affect three CBMs (DCBM, Label-free CBM, Post-hoc CBM)
on a frozen CLIP ViT-B/16, on ImageNet and CUB, and find:

- **Corruption hurts all three CBMs.** Accuracy drops by up to 66 points on ImageNet and 73 on CUB, depending on corruption type and severity. Gaussian noise is harshest for every model on both datasets.
- **The damage shows mainly in the concept activations.** At the harshest severity the CLIP embedding keeps a cosine similarity of at least 0.59 with its clean counterpart, yet the standardized concept activations are re-ranked so that the top concept changes in 82–91% of images on ImageNet and 89–100% on CUB on average.
- **The reordering is uneven across concepts, and the stable ones can be found.** A per-concept shift score $d_k$, estimated on paired training images, measures how far each concept moves under corruption. A linear head retrained with the model's own recipe on the most stable concepts beats the deployed head on corrupted images for all three models, by 0.7–1.3 points on ImageNet and 1.8–9.5 points on CUB (severity-3 mean over ten corruption types), while a random subset of the same size never does. Clean accuracy drops by at most 0.5 points (1.6 for one model).

## Setup

```bash
git clone --recursive https://github.com/kexinkk/cbm-in-the-wild.git
cd cbm-in-the-wild
conda create -n cbm-wild python=3.11 -y && conda activate cbm-wild
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -e . git+https://github.com/openai/CLIP.git
export DCBM_REPO=$PWD/third_party/DCBM LFCBM_REPO=$PWD/third_party/Label-free-CBM
```

Datasets are read from `./data` (override with `DCBM_DATA_DIR`): ImageNet-1k, CIFAR-10 and
CUB-200-2011 as image folders (`scripts/data_prep/cub_download.py` fetches CUB), and the
distributed [ImageNet-C / CIFAR-10-C](https://github.com/hendrycks/robustness) files for motion
blur, Gaussian noise, JPEG compression and fog. The six sensor corruptions are generated on the
fly (`src/cbm_in_the_wild/corruptions/sensor_c.py`); CUB has no distributed CUB-C, so all ten
corruptions are synthesised there (`src/cbm_in_the_wild/cub_corruption_eval.py`). Run corruption
jobs with `PYTHONHASHSEED=0` so their per-image masks match ours. Rebuilding a DCBM concept bank
also needs [SAM2](https://github.com/facebookresearch/sam2), installed from `third_party/DCBM`.

## Checkpoints

```bash
bash scripts/download_checkpoints.sh   # ~40 MB from the GitHub release v1.2, unpacked in place
```

| Model (CLIP ViT-B/16) | Concepts | Clean top-1 accuracy (%) |
|---|---|---|
| ImageNet DCBM | 2048 SAM2-crop medoids | 69.77 |
| ImageNet Label-free CBM | 4589 text concepts | 75.48 |
| ImageNet Post-hoc CBM | 4589 text concepts | 72.04 |
| CUB DCBM | 1024 SAM2-crop medoids | 75.75 |
| CUB Label-free CBM | 329 text concepts | 75.13 |
| CUB Post-hoc CBM | 112 attribute CAVs | 77.67 |
| Zero-shot CLIP / linear probe | none | 68.3 / 79.7 (ImageNet), 55.4 / 81.4 (CUB) |

CIFAR-10 models are included. Deployed is the best of three seeds on the clean test split.
For DCBM we release the concept embeddings and crop ids, not the crops themselves, which are
pieces of ImageNet / CUB images. Every deployed model is registered in
`src/cbm_in_the_wild/families.yaml`, which the selection and head-protocol runners read.

## Running

Each directory under `experiments/` holds the runner, its `config.yaml` and our result files.

In the paper, $d_k$ is estimated on paired **training** images: the full training split on CUB, and
a disjoint pool of 50 images per class on ImageNet. These are the result arms `dkd<K>`
(`dknd<K>` for the relative shift $\tilde d_k$ of PCBM on CUB). $K^\star$ is chosen by corrupted
accuracy on the training split, and every reported accuracy is on the test set. The arms
`dk<K>` / `dkn<K>` hold the test-split estimate, which the appendix compares against.

| Paper | Experiment | Entry point |
|---|---|---|
| DCBM reproduction | `imagenet_baseline`, `cub_baseline` | `scripts/data_prep/{imagenet,cub}_*` (bank), then `run.py` |
| LF-CBM and PCBM models | `{imagenet,cub}_{lfcbm,pcbm}_genericity` | `train_lfcbm.py`, `train_pcbm.py --bank mmL` (ImageNet) / `--bank cav_attr` (CUB) |
| Corruption calibration | `corruption_baselines`, `cub_corruption_calibration` | `run.py` |
| Stage-wise propagation (Section 3, Appendix D) | `{imagenet,cub}_c_propagation`, `{imagenet,cub}_{lfcbm,pcbm}_genericity` | `run_cell.py --task-id 0..49`, `embed_corrupted_test.py` (CUB), `run_propagation.py` |
| Per-concept shift $d_k$ on the training split | `imagenet_dk_disjoint_pool` (ImageNet), `pruned_concepts_retrain_xfamily` (CUB) | `embed_train_pool.py`, `compute_dk.py`; `run.py --phase dk` |
| Concept selection, head retrained (Section 4: figure and plateau table) | ImageNet: `imagenet_pruned_bank_deployed_retrain` (DCBM), `imagenet_pruned_concepts_family_retrain` (LF-CBM, PCBM); CUB: `pruned_concepts_retrain_xfamily` | ImageNet: `run.py --phase {train,eval}` (`run_vast.py` for the DCBM `dkd` cells); CUB: `run.py`; table: `pruned_concepts_retrain_xfamily/aggregate_dkd.py` |
| Relative shift $\tilde d_k$ for PCBM on CUB | `pruned_concepts_retrain_xfamily`, `cub_pcbm_dkn_consistency` | `run_dkn.py`, `aggregate.py` |
| Head protocols (Appendix E: zero-out, $L_2$ refit, own-penalty refit, retrain) | `cub_pruned_head_protocols`, `imagenet_pruned_valpool_refit`, `imagenet_dk_zero_out`, `dk_zero_out_sweep`, `protocol_kdagger_table` | `run.py`, `run_l2_sweep.py`, `run_reg_sweep.py`, `run_vast_dcbm.py`, `build_table.py` |
| Three estimates of $d_k$ (training split, test split, LOCO) | `imagenet_dk_disjoint_pool`, `imagenet_loco_bestk`, `pruned_concepts_retrain_xfamily` (CUB arms `dkd<K>`, `dk<K>`, `loco_<c>_<K>`) | `compute_dk.py`, `score.py`, `aggregate.py` |
| Zero-shot and linear-probe references | `zs_lp_baseline` | `run_zs_lp.py --dataset {imagenet,cub}` |
| DCBM case study: capacity and crop geometry | `imagenet_concept_shift_robust_set`, `imagenet_crop_quality_dk`, `imagenet_pruned_bank_deployed_retrain` (arms `dkdres<K>`, `geom<K>`, `native<K>`) | `ablation_capacity_matched.py`, `run.py`, `run_causal.py`, `causal_pool.py` |

The retrain runners are resumable: each call trains until a wall budget (`TRAIN_DEADLINE`
for DCBM, `TIME_BUDGET_S` for LF-CBM/PCBM), and rerunning the same command continues.

```bash
python experiments/imagenet_pruned_bank_deployed_retrain/run.py --phase train --arm dkd1200 --seed 0
python experiments/imagenet_pruned_bank_deployed_retrain/run.py --phase eval
python experiments/imagenet_pruned_concepts_family_retrain/run.py --family lfcbm --arm dkd3600 --seed 0
python experiments/pruned_concepts_retrain_xfamily/run.py --phase dk --ds cub                 # d_k grids + deployed reference
python experiments/pruned_concepts_retrain_xfamily/run.py --phase train --ds cub --family dcbm --only dkd256:0
python experiments/pruned_concepts_retrain_xfamily/aggregate_dkd.py                           # plateau table, both datasets
```

The training-split estimates of $d_k$ read corrupted copies of training images from
`data/train_cells/<dataset>/` (override with `CBM_TRAIN_CELL_ROOT`), written by
`experiments/imagenet_dk_disjoint_pool/embed_train_pool.py` (ImageNet) and
`experiments/cub_lfcbm_genericity/embed_corrupted_test.py --split train` (CUB).

The paper's selection figures are redrawn from the result files into `figures/`:

```bash
python experiments/imagenet_pruned_bank_deployed_retrain/paper_figures.py --disjoint
python experiments/pruned_concepts_retrain_xfamily/cub_genericity_figure.py --disjoint --dkn pcbm \
    --out figures/cub_genericity_2panel_retrain_pcbmdkn_dkd.pdf
```

Without `--disjoint`, both scripts draw the test-split comparison instead.

## Reference

If you use our work, we would appreciate it if you cite the following BibTeX citation:

```bibtex
@inproceedings{zhang2026cbmwild,
  title         = {Concept Bottleneck Models in the Wild: Assessing Interpretability under Image Corruptions},
  author        = {Zhang, Kexin and Prasse, Katharina and Fatima, Mishal and Keuper, Margret},
  booktitle     = {NeurIPS 2026 Workshops},
  year          = {2026},
  eprint        = {2611.40767},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.40767}
}
```

## Acknowledgements

This code builds on [DCBM](https://github.com/KathPra/DCBM),
[Label-free CBM](https://github.com/Trustworthy-ML-Lab/Label-free-CBM),
[Post-hoc CBM](https://github.com/mertyg/post-hoc-cbm) (all in `third_party/`),
[CLIP](https://github.com/openai/CLIP), [SAM2](https://github.com/facebookresearch/sam2),
[ImageNet-C](https://github.com/hendrycks/robustness) and [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/).
Released under the MIT license.
