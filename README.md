#  Attribute knowledge-guided aircraft recognition framework

This repository provide the source code of our method, detailed response and additional experiments.

## Installation

Create a Python 3.11 environment and install the pinned dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training and evaluation default to CUDA. Use `cpu` for the shell scripts or `--device cpu` for the Python commands on a CPU-only machine.

## Data Preparation

Place the prepared data under `datasets/data/`. This project uses the subset of FAIR-CSAR. [FAIR-CSAR-V1.0 dataset](https://doi.org/10.57760/sciencedb.radars.00019)

```text
datasets/data/
├── FAIR-CSAR/
│   ├── SL-TRAINVAL/
│   │   └── Pics/
│   │       ├── Images/<class>/<sample_id>.png
│   │       ├── Mats/<class>/<sample_id>.mat
│   │       └── Meta/<class>/<sample_id>.json
│   └── SL-TEST/
│       └── Pics/
│           ├── Images/<class>/<sample_id>.png
│           ├── Mats/<class>/<sample_id>.mat
│           └── Meta/<class>/<sample_id>.json
├── train_stats.json
├── prior_manifest.csv
├── priors/
│   ├── train/<class>/
│   │   ├── <sample_id>.npz
│   │   └── <sample_id>.json
│   ├── val/<class>/
│   │   ├── <sample_id>.npz
│   │   └── <sample_id>.json
│   └── test/<class>/
│       ├── <sample_id>.npz
│       └── <sample_id>.json
└── torch/
    └── hub/
        └── checkpoints/
            └── vit_b_16-c867db91.pth
```

The seven `<class>` directory names are `Airbus_A220`, `Airbus_A320`, `Airbus_A330`, `Boeing737`, `Boeing747`, `Boeing767`, and `Boeing777`.

- `Images` stores PNG crops. The current training and evaluation loader reads each MAT crop from `Mats` and the matching JSON from `Meta`. The MAT file contains a two-dimensional `complex64` array named `data`. The JSON supplies acquisition information and viewing angles.
- The loader splits `SL-TRAINVAL` by acquisition using five stratified group folds, validation fold `0`, and seed `17`. The train, validation, and test splits contain 9,798, 2,546, and 1,904 samples, respectively.
- The loader converts the complex crops to `log1p` amplitude, normalizes using bounds in `train_stats.json`, and resizes the inputs to 224 × 224 pixels. The normalization bounds and incidence-angle statistics come from the grouped training split. [Preprocessing code](datasets/preprocessing.py)
- `prior_manifest.csv` maps each split and sample ID to an NPZ file containing soft and binary support maps (`M` and `B`) and a JSON summary. Manifest paths are relative to the manifest directory.
- By default, the model is initialized with ImageNet-1K pretrained ViT-B/16 weights, stored at `datasets/data/torch/hub/checkpoints/vit_b_16-c867db91.pth`. [ViT-B/16 initialization weights](https://download.pytorch.org/models/vit_b_16-c867db91.pth)


## Training

```bash
bash train.sh      # CUDA
bash train.sh cpu  # CPU
```

The launcher uses seed `17` and batch size `32`. The default schedule allows up to 30 epochs, with early stopping after at least 15 epochs and 8 epochs without an improvement in validation Macro-F1. The checkpoint with the highest grouped validation Macro-F1 is saved as `best.pt`. The launcher then reloads it and evaluates the full validation and test splits. [Default configuration](configs/default.yaml)

Each run writes `config.yaml`, `best.pt`, `history.json`, `metrics.csv`, `train_loss.png`, `macro_f1.png`, and `final_evaluation.json` under `results/train_YYYYMMDD_HHMMSS/`. To choose a configuration and output directory name explicitly, use the Python entry point with a fresh run name.

```bash
python -m scripts.train --config configs/default.yaml --run-name train_custom --device cuda --final-evaluation
```

## Evaluation

Use the default saved checkpoint or pass the checkpoint and effective configuration from a training run. Replace `train_YYYYMMDD_HHMMSS` with the actual run directory.

```bash
bash evaluate.sh
bash evaluate.sh results/train_YYYYMMDD_HHMMSS/best.pt results/train_YYYYMMDD_HHMMSS/config.yaml
```

The default command uses `results/best_saved.pt` and evaluates the full test split. It writes `metrics.json`, `predictions.csv`, `logits.npz`, and `debug_evidence.json` under `results/evaluation_YYYYMMDD_HHMMSS/test/`. The terminal summary includes per-class F1, Macro-F1, balanced accuracy, overall accuracy, and Cohen's kappa.

`debug_evidence.json` records 20 cases where incorporating knowledge corrected the visual model’s prediction, along with attribute-level scores for inspecting each decision. 

`logits.npz` stores the ground-truth labels and class scores before and after knowledge fusion for all 1,904 test samples, enabling prediction comparisons and metric computation.

For validation or a custom output directory, call the Python evaluator directly.

```bash
python -m scripts.evaluate --checkpoint results/best_saved.pt --split val --output-dir results/validation
```

## Rebuttal Experiment
To further validate the proposed method and address the reviewers' concerns, we conduct four additional experiments investigating physical attribute correlations, the effectiveness of attribute supervision and geometric priors, and the reliability of attribute-based physical reasoning. In the experiment identifiers, **R** and **P** denote the reviewer number and the paragraph number in the corresponding review, respectively (e.g., R1-P3 refers to Paragraph 3 of Reviewer 1's comments).

- **[R1-P3: Physical attribute correlations](#r1-p3)** — Incorporate family-specific covariance matrices into probabilistic attribute matching to investigate the impact of correlations among continuous physical attributes.

- **[R2-P1: Effectiveness of attribute supervision](#r2-p1-attribute)** — Randomly shuffle attribute-class correspondences to assess the contribution of correct attribute supervision.

- **[R2-P1: Effectiveness of the geometric prior](#r2-p1-spatial)** — Replace the proposed geometric prior with centered Gaussian and bounding rectangle priors to evaluate its effectiveness against simpler spatial priors.

- **[R3-P3: Reliability of physical reasoning](#r3-p3)** — Evaluate the prediction accuracy of continuous and discrete attributes to assess the reliability of attribute predictions underlying the physical reasoning mechanism.


Run all five checkpoint evaluations by default, or specify an experiment group (`R1-P3`, `R2-P1`, or `R3-P3`) as a command-line argument to evaluate the corresponding experiments.

```bash
# Evaluate all experiments
python rebuttal_experiments/evaluate_metrics.py

# Evaluate a specific experiment group
python rebuttal_experiments/evaluate_metrics.py R2-P1
```

Place the checkpoints at the following project-relative paths.

<table>
  <thead>
    <tr>
      <th>Group</th>
      <th>Experiment setting</th>
      <th>Checkpoint</th>
      <th>Test Macro-F1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a id="r1-p3"></a>R1-P3 Attribute correlations</td>
      <td>Physical attribute correlations</td>
      <td><code>rebuttal_experiments/R1-P3/uniform_multivariate.pt</code></td>
      <td>58.44%</td>
    </tr>
    <tr>
      <td><a id="r2-p1-attribute"></a>R2-P1 Effectiveness</td>
      <td>Shuffled attribute-class correspondences</td>
      <td><code>rebuttal_experiments/R2-P1/attribute_shuffle.pt</code></td>
      <td>56.08%</td>
    </tr>
    <tr>
      <td rowspan="2"><a id="r2-p1-spatial"></a>R2-P1 Trivial spatial prior</td>
      <td>Centered Gaussian prior</td>
      <td><code>rebuttal_experiments/R2-P1/center_gaussian.pt</code></td>
      <td>58.58%</td>
    </tr>
    <tr>
      <td>Rectangle prior</td>
      <td><code>rebuttal_experiments/R2-P1/rectangle.pt</code></td>
      <td>57.86%</td>
    </tr>
    <tr>
      <td><a id="r3-p3"></a>R3-P3 Physical Reasoning</td>
      <td>Attribute accuracy</td>
      <td><code>results/best_saved.pt</code></td>
      <td>58.80%</td>
    </tr>
  </tbody>
</table>

<!-- | Group | Experiment setting | Checkpoint | Test Macro-F1 |
| --- | --- | --- | ---: |
| <a id="r1-p3"></a> R1-P3 Attribute correlations | Physical attribute correlations | `rebuttal_experiments/R1-P3/uniform_multivariate.pt` | 58.44% |
| <a id="r2-p1-attribute"></a> R2-P1 Effectiveness | Shuffled attribute-class correspondences | `rebuttal_experiments/R2-P1/attribute_shuffle.pt` | 56.08% |
| <a id="r2-p1-spatial"></a> R2-P1 Trivial spatial prior | Centered Gaussian prior | `rebuttal_experiments/R2-P1/center_gaussian.pt` | 58.58% |
| R2-P1 Trivial spatial prior | Rectangle prior | `rebuttal_experiments/R2-P1/rectangle.pt` | 57.86% |
| <a id="r3-p3"></a> R3-P3 Physical Reasoning | Attribute accuracy | `results/best_saved.pt` | 58.80% | -->


Each experiment group stores `metrics.csv` and one `<experiment_name>_predictions.csv` in its directory. The `pred_final` column contains the final aircraft prediction. 

R3-P3 also writes `attribute_metrics.csv`, which scores continuous and categorical predictions against the true aircraft family's prototypes. To print the R3-P3 attribute scores without replacing its CSV files, run the command below. Use `--attribute-method interval` to score against the prototype intervals.

```bash
python rebuttal_experiments/evaluate_metrics.py R3-P3 --attribute-method strict-0.15 --dry-run
```

## Rebuttal Citation List

All references cited in our rebuttal are listed below.

- **FAIR-CSAR dataset.** Y. Wu et al. “FAIR-CSAR: A Benchmark Dataset for Fine-Grained Object Detection and Recognition Based on Single-Look Complex SAR Images.” *IEEE Transactions on Geoscience and Remote Sensing*, vol. 63, pp. 1–22, 2025. [Paper DOI](https://doi.org/10.1109/TGRS.2024.3519891) · [Dataset DOI](https://doi.org/10.57760/sciencedb.radars.00019)
- D. Huynh and E. Elhamifar. “Fine-Grained Generalized Zero-Shot Learning via Dense Attribute-Based Attention.” *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 4482–4492, 2020. [DOI](https://doi.org/10.1109/CVPR42600.2020.00454) · [Open-access PDF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Huynh_Fine-Grained_Generalized_Zero-Shot_Learning_via_Dense_Attribute-Based_Attention_CVPR_2020_paper.pdf)
- G. Lei, J. Chen, and L. Du. “SAR target zero-shot recognition with global-local dual-branch attribute learning network.” *IET Conference Proceedings* (IET International Radar Conference, IRC 2025), vol. 2025, no. 52, pp. 1365–1372, 2026. [DOI](https://doi.org/10.1049/icp.2026.0628)
- Y. Li et al. “COMAE: COMprehensive Attribute Exploration for Zero-shot Hashing.” *Proceedings of the 2025 International Conference on Multimedia Retrieval (ICMR)*, pp. 733–742, 2025. [DOI](https://doi.org/10.1145/3731715.3733294)
- Q. Xu, J. Wang, B. Jiang, and B. Luo. “Fine-Grained Visual Classification via Internal Ensemble Learning Transformer.” *IEEE Transactions on Multimedia*, vol. 25, pp. 9015–9028, 2023. [DOI](https://doi.org/10.1109/TMM.2023.3244340)
