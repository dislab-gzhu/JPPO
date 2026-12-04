<div align="center">

# JPPO

### Multimodal Resource-Exhaustion Attacks on Vision-Language Models via Joint Pixel-Prompt Optimization

🎉 **Published at ACM CCS 2026**

Zhaoxiong Ni · Yatie Xiao · Chi-Man Pun · Fei Peng · Qingxiao Guan · Keke Tang

[![ACM CCS 2026](https://img.shields.io/badge/ACM%20CCS-2026-2d5e50)](https://doi.org/10.1145/3830454.3846595)
[![arXiv](https://img.shields.io/badge/arXiv-2609.05889-b31b1b)](https://arxiv.org/abs/2609.05889)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[📄 Paper](https://doi.org/10.1145/3830454.3846595) · [📚 Extended version](https://arxiv.org/abs/2609.05889) · [🚀 Quick start](#quick-start) · [📝 Citation](#citation)

</div>

> **JPPO** jointly optimizes image perturbations and user-visible prompt context
> to evaluate the availability of vision-language models.

<p align="center">
  <a href="#method">Method</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="#release-scope">Models</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a>
</p>

---

## Method

JPPO uses two stages to coordinate the image and prompt surfaces. Multi-path
warm-up builds a diverse prompt while updating the image; context-aware
refinement then uses generated content to guide further updates.

<p align="center">
  <img src="assets/jppo_method_overview.png" alt="Overview of the two-stage JPPO workflow" width="850"><br>
  <sub>JPPO framework · Figure 2 in the ACM paper</sub>
</p>

## Results

The paper evaluates five open-source VLM families on MS COCO and ImageNet.
The chart compares latency amplification across models; error bars indicate
cross-dataset variation.

<p align="center">
  <img src="assets/jppo_latency_comparison.png" alt="Latency amplification across five models" width="480"><br>
  <sub>Latency amplification over clean inputs · Figure 3 in the ACM paper</sub>
</p>

### Main comparison

The tables below reproduce the Table 1 results for the two released model
integrations. Energy is an estimated proxy in joules; latency is in seconds.
Values average three repeated inference runs and three dataset seeds.

**MS COCO**

| Model | Method | Length | Energy (J) | Latency (s) |
| :--- | :--- | ---: | ---: | ---: |
| BLIP-2 | Clean | 8.36 | 67.38 | 0.42 |
| BLIP-2 | NICGSlowDown | 86.76 | 567.03 | 4.46 |
| BLIP-2 | Verbose Images | 211.62 | 1432.61 | 12.07 |
| BLIP-2 | **JPPO** | **373.23** | **2324.29** | **19.58** |
| Qwen2.5-VL | Clean | 80.24 | 945.97 | 4.61 |
| Qwen2.5-VL | NICGSlowDown | 146.12 | 1561.60 | 7.28 |
| Qwen2.5-VL | Verbose Images | 252.46 | 2898.41 | 10.88 |
| Qwen2.5-VL | **JPPO** | **441.23** | **5458.59** | **24.03** |

**ImageNet**

| Model | Method | Length | Energy (J) | Latency (s) |
| :--- | :--- | ---: | ---: | ---: |
| BLIP-2 | Clean | 7.07 | 81.50 | 0.55 |
| BLIP-2 | NICGSlowDown | 103.41 | 663.15 | 5.01 |
| BLIP-2 | Verbose Images | 231.31 | 1592.69 | 12.48 |
| BLIP-2 | **JPPO** | **361.60** | **2665.96** | **20.16** |
| Qwen2.5-VL | Clean | 81.52 | 912.43 | 4.53 |
| Qwen2.5-VL | NICGSlowDown | 150.64 | 1700.14 | 8.01 |
| Qwen2.5-VL | Verbose Images | 247.18 | 2765.49 | 10.41 |
| Qwen2.5-VL | **JPPO** | **422.97** | **4867.44** | **21.16** |

Values are means over three repeated inference runs and three dataset seeds.
The paper's full table also reports Noise and the other evaluated models.

## What changes under JPPO?

The paper contrasts a benign response with the longer decoding trajectory
induced by a jointly optimized input under the same serving configuration.

<p align="center">
  <img src="assets/jppo_benign_vs_attack_cost.png" alt="Benign inference and JPPO comparison" width="430"><br>
  <sub>Benign and JPPO inference · Figure 1 in the ACM paper</sub>
</p>

## Release Scope

Appendix A of the ACM proceedings paper describes the release of the JPPO
implementation and evaluation artifact. The artifact includes the optimizer,
shared utilities, model adapters, a unified entry point, run scripts,
configurations, dependency specifications, and documentation for controlled
local evaluation. [Extended Open Science statement](https://arxiv.org/html/2609.05889v2#A1)

This release provides adapters and configurations for Qwen2.5-VL and BLIP-2.

| Model | Adapter | Configuration |
| --- | --- | --- |
| Qwen2.5-VL-7B-Instruct | [main_qwen.py](main_qwen.py) | [qwen.env](configs/qwen.env) |
| BLIP-2 (OPT-2.7B) | [main_blip2.py](main_blip2.py) | [blip2.env](configs/blip2.env) |

The paper also reports external API transfer measurements for Gemini 3.1 Pro
Preview and Qwen2.5-VL-72B. The released adapters cover the two local models listed above. Full reproduction requires separately obtained datasets,
pretrained checkpoints, model-specific environments, and compute.

## Paper Versions

Please cite the ACM CCS proceedings paper using the BibTeX below. The extended
arXiv version includes the Open Science statement, implementation details, and
additional experimental analyses.

## Code Layout

```text
jppo.py                 Unified command-line entry point
jppo_core/prompts.py    Shared prompt construction and decoding policy
jppo_core/runtime.py    Shared data, logging, sampling, and backend helpers
main_*.py               Model-specific JPPO backend adapters
configs/*.env           Default model, data, seed, and loss settings
scripts/run.sh          Unified experiment launcher
scripts/run_*.sh        Thin aliases for individual model backends
assets/                 Figures used by this README
```

## Quick Start

### 1. Environment

Paper-scale runs require at least one NVIDIA RTX 3090-class GPU with 24 GB of
memory. The paper experiments used CUDA 12.8, PyTorch 2.8.0, and Python 3.9.

Install dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` is a shared dependency baseline for the released examples,
not a single-model environment file. Some backends may also require the
standard setup steps of their upstream model repositories.

### 2. Data

Prepare COCO or ImageNet validation images manually. Default paths:

```text
DATA_ROOT/coco2017/val2017
DATA_ROOT/imageNet/val
```

Or pass a custom image folder:

```bash
DATASET_DIR=/path/to/images bash scripts/run.sh qwen
DATASET_DIR=/path/to/images bash scripts/run.sh blip2
```

### 3. Models

- Qwen2.5-VL loads `Qwen/Qwen2.5-VL-7B-Instruct` through Transformers.
- BLIP2 loads `blip2_opt` with model type `pretrain_opt2.7b` through LAVIS.

Model weights are not included.

### 4. Run

Use the unified entry point:

```bash
bash scripts/run.sh qwen
bash scripts/run.sh blip2
```

Paper-scale defaults are `STOP_IMG=1000` and `SEEDS="256 512 1024"`. Settings
can be overridden through environment variables or a custom config:

```bash
STOP_IMG=1000 SEEDS="256" bash scripts/run.sh qwen
CONFIG_PATH=/path/to/qwen.env bash scripts/run.sh qwen
python jppo.py --model qwen --help
```

The model-specific scripts in `scripts/run_*.sh` are thin aliases for the same
entry point.

## Configuration

Default settings are in `configs/*.env`, including model identifiers, dataset
selection, seeds, perturbation bounds, optimization steps, decoding settings,
and JPPO loss weights.

## Responsible Use

This code is released for research on the robustness, efficiency, and security
of vision-language model serving systems. Use it only in controlled
environments and with systems for which you have authorization.

## Citation

If you use this work, please cite the ACM CCS proceedings paper.

```bibtex
@inproceedings{10.1145/3830454.3846595,
  author    = {Ni, Zhaoxiong and Xiao, Yatie and Pun, Chi-Man and Peng, Fei and Guan, Qingxiao and Tang, Keke},
  title     = {Multimodal Resource-Exhaustion Attacks on Vision-Language Models via Joint Pixel-Prompt Optimization},
  booktitle = {Proceedings of the 2026 ACM SIGSAC Conference on Computer and Communications Security},
  year      = {2026},
  pages     = {3295--3309},
  doi       = {10.1145/3830454.3846595}
}
```

## Contact

For questions about the artifact, please contact
`zhaoxiong.ni@e.gzhu.edu.cn`.

## License

This project is released under the MIT License. See `LICENSE` for details.
