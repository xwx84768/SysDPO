# SysDPO: Aligning Compound AI Systems via System-level DPO

[![arXiv](https://img.shields.io/badge/arXiv-2502.17721-b31b1b.svg)](https://arxiv.org/abs/2502.17721)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official implementation of **[Aligning Compound AI Systems via System-level DPO](https://arxiv.org/abs/2502.17721)** (NeurIPS 2025).

> **Xiangwen Wang\*, Yibo Jacky Zhang\*, Zhoujie Ding, Katherine Tsai, Haolun Wu, Sanmi Koyejo**

Compound AI systems—comprising multiple interacting components such as LLMs, diffusion models, and external tools—demonstrate remarkable capabilities but are difficult to align with human preferences. SysDPO extends Direct Preference Optimization (DPO) to enable **joint system-level alignment** without requiring differentiable connections between components.

---

## Overview

We formulate compound AI systems as Directed Acyclic Graphs (DAGs) and introduce two variants:

- **SysDPO-Direct**: For scenarios where system-specific preference data is constructed from the compound system's behavior.
- **SysDPO-Sampling**: For scenarios using existing preference datasets by marginalizing over intermediate component outputs.

We demonstrate SysDPO on two applications:
1. **LLM + Diffusion Model alignment** — jointly aligning an LLM prompt generator with a Stable Diffusion image generator.
2. **Multi-LLM collaboration alignment** — jointly aligning a Mixture-of-Agents (MoA) system.

---

## Installation

```bash
git clone https://github.com/xwx84768/SysDPO.git
cd SysDPO

conda create -n sysdpo python=3.10 -y
conda activate sysdpo

# Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
pip install -e .
```

---

## Application 1: LLM + Diffusion Model

An LLM generates image prompts; a diffusion model generates images from those prompts. SysDPO jointly aligns both components using image quality scores.

### Step 1: Download the Regressor Model

The regressor scores generated images on aesthetic attributes. It is a ResNet-50 model from [Latent2im](https://github.com/KelestZ/Latent2im) (Zhuang et al., ICLR 2021).

```bash
pip install gdown
export REGRESSOR_PATH="/path/to/regressor.model"
gdown --fuzzy 'https://drive.google.com/file/d/1sGkNf1oDgTOOn98YflUKGmKvqDeyLNb4/view?usp=drive_link' -O $REGRESSOR_PATH
```

### Step 2: Generate Training Dataset

```bash
export PROMPTS_FILE="./datasets/examples/prompts.json"
export DATASET_OUTPUT_DIR="./data/dataset"
export REGRESSOR_PATH="/path/to/regressor.model"


./scripts/data/generate_llm_diffusion_dataset.sh
```

This generates a CSV dataset and saves test prompts to `$DATASET_OUTPUT_DIR/test_prompts.json`.

### Step 3: Train

```bash
export DATASET_NAME="./data/dataset/dataset_train.csv"
export IMAGE_FOLDER="./data/dataset/images"
export TRAINING_OUTPUT_DIR="./outputs/training"

./scripts/train/train_llm_diffusion_sysdpo.sh
```

Key training arguments:
| Argument | Description |
|---|---|
| `--pretrained_model_name_or_path` | Diffusion model (e.g. `runwayml/stable-diffusion-v1-5`) |
| `--pretrained_lm_model_name_or_path` | LLM (e.g. `meta-llama/Meta-Llama-3-8B-Instruct`) |
| `--beta_dpo` | KL penalty for diffusion DPO loss (default: 5000) |
| `--lm_beta_dpo` | KL penalty for LM DPO loss (default: 0.1) |
| `--lm_lora` / `--unet_lora` | Use LoRA for LM / UNet |
| `--only_train_lm` / `--only_train_unet` | Train only one component |
| `--sdxl` | Use SDXL instead of SD1.5 |

### Step 4: Evaluate

```bash
export MODEL_PATH="./outputs/training/model-100/lm"
export UNET_PATH="./outputs/training/model-100/unet"
export OUTPUT_PATH="./eval_results"
export TEST_PROMPTS_FILE="./data/dataset/test_prompts.json"
export REGRESSOR_PATH="/path/to/regressor.model"

./scripts/eval/eval_llm_diffusion.sh
```

---

## Application 2: Multi-LLM Collaboration

A Mixture-of-Agents (MoA) system where mid-layer LLMs produce reference responses synthesized by an output LLM. SysDPO jointly aligns all components.

### Step 1: Train

```bash
export TRAINING_OUTPUT_DIR="./outputs/multi_llm_training"

./scripts/train/train_multi_llm_sysdpo.sh
```

Key training arguments:
| Argument | Description |
|---|---|
| `--output_model_path` | Output (aggregator) LLM path |
| `--mid_model_path_list` | Comma-separated paths to mid-layer LLMs |
| `--rounds` | Number of MoA rounds before final output |
| `--num_sample` | Number of intermediate samples per step |
| `--beta` | KL penalty for DPO loss |
| `--dataset_name` | HuggingFace dataset (default: `Intel/orca_dpo_pairs`) |
| `--lora` | Use LoRA for all models |

### Step 2: Evaluate

```bash
export OUTPUT_MODEL_PATH="./outputs/multi_llm_training/model_50/output_model_..."
export REFERENCE_MODELS_PATHS="./outputs/multi_llm_training/model_50/mid_model_0_..."

./scripts/eval/eval_multi_llm.sh
```

---

## Repository Structure

```
SysDPO/
├── sysdpo/
│   ├── llm_diffusion/        # LLM + Diffusion application
│   │   ├── train.py          # Joint training script
│   │   ├── eval.py           # Evaluation (multi-GPU)
│   │   ├── sysdiffusion.py   # SysDiffusion compound system
│   │   ├── generate_dataset.py
│   │   └── prepare_dataset.py
│   ├── multi_llm/            # Multi-LLM collaboration application
│   │   ├── train.py          # Joint training script
│   │   ├── eval.py           # Evaluation
│   │   └── utils.py          # MoA generation utilities
│   └── utils/
│       ├── regressor.py      # Image attribute regressor
│       └── system_prompt.py  # LLM prompt templates
├── scripts/
│   ├── train/                # Training launch scripts
│   ├── eval/                 # Evaluation scripts
│   └── data/                 # Dataset generation scripts
├── configs/                  # FSDP/accelerate configs
└── datasets/                 # Dataset format examples and prompts
```

---

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{wang2025aligning,
  title={Aligning compound ai systems via system-level dpo},
  author={Wang, Xiangwen and Zhang, Yibo Jacky and Ding, Zhoujie and Tsai, Katherine and Wu, Haolun and Koyejo, Sanmi},
  journal={arXiv preprint arXiv:2502.17721},
  year={2025}
}
```

---

## Acknowledgments

- The LLM+Diffusion training script (`sysdpo/llm_diffusion/train.py`) is adapted from [Diffusion-DPO](https://github.com/SalesforceAIResearch/DiffusionDPO) (Wallace et al., 2023).
- The Multi-LLM generation pipeline (`sysdpo/multi_llm/utils.py`) is adapted from [Mixture-of-Agents (MoA)](https://github.com/togethercomputer/MoA) (Wang et al., 2024).
- The image attribute regressor (`sysdpo/utils/regressor.py`) and its pretrained checkpoint are from [Latent2im](https://github.com/KelestZ/Latent2im) (Zhuang et al., ICLR 2021).
- We thank the [Hugging Face](https://huggingface.co/) team for the `diffusers` and `transformers` libraries.

---

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
