# HybridEmo

> [Yan Zhou](https://zhouyan19.github.io/zhouyan/), [Yun Hong](https://hongyun2002.github.io/), [Yang Feng](https://people.ucas.edu.cn/~yangfeng)

<p align="left">
  <a href="https://arxiv.org/abs/2608.30325"><img src="https://img.shields.io/badge/arXiv-2608.30325-b31b1b.svg?logo=arxiv" alt="arXiv"></a>
  <a href="https://zhouyan19.github.io/HybridEmo-demo/"><img src="https://img.shields.io/badge/Demo-HybridEmo-blue.svg?logo=github" alt="Demo"></a>
  <a href="https://huggingface.co/collections/ICTNLP/hybridemo"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Collection-FFD21E.svg" alt="Hugging Face Collection"></a>
</p>
Official repository for paper **"Sequential Trajectories and Simultaneous Blending: Multi-Emotion Modeling for Instruction-Following TTS."**

## 💡 Overview

HybridEmo is developed by post-training [CosyVoice 3](https://github.com/QwenAudio/CosyVoice) for instruction-following multi-emotion speech synthesis. It is designed to model complex emotional expressions within a single utterance and supports two complementary generation tasks:

- **Emotion trajectory:** multiple emotions are expressed sequentially and evolve over the course of an utterance.
- **Emotion blending:** multiple emotions are expressed simultaneously throughout an utterance.

Given a natural-language instruction and synthesis text, HybridEmo generates speech that follows the specified emotional trajectory or blended emotional state. Audio samples are available on our [demo page](https://zhouyan19.github.io/HybridEmo-demo/).

## 📝 Training Scheme

<p align="center">
  <img src="assets/reward.png" width="100%" alt="Overview of the HybridEmo training framework">
</p>

HybridEmo is post-trained with Group Relative Policy Optimization (GRPO) using a sample-aware hybrid reward. Given synthesis text, a natural-language emotion instruction, and timbre reference audio, the TTS policy generates candidate speech samples. A task-type router then selects the appropriate reward branch: all samples receive an ASR reward for intelligibility, while trajectory samples additionally receive a segment-level emotion consistency reward and blending samples receive a GMM-based mixture-density reward. These rewards are combined according to the sample type and used to guide the GRPO update toward instruction-aligned multi-emotion speech generation.

## ⚙ Environment Setup

The inference code is based on [CosyVoice](https://github.com/QwenAudio/CosyVoice). We recommend using Python 3.10 and a CUDA-enabled Linux environment.

```bash
# Clone HybridEmo together with the pinned CosyVoice submodule.
git clone --recursive https://github.com/ictnlp/HybridEmo.git
cd HybridEmo

conda create -n hybridemo python=3.10 -y
conda activate hybridemo

# Install the CosyVoice dependencies.
pip install -r third_party/CosyVoice/requirements.txt
```

If you have already cloned HybridEmo without `--recursive`, initialize the submodule with:

```bash
git submodule update --init --recursive
```

On Ubuntu, `sox` may also be required:

```bash
sudo apt-get install sox libsox-dev
```

## 💭 Inference

Download the HybridEmo model checkpoint from our [Hugging Face Collection](https://huggingface.co/collections/ICTNLP/hybridemo), which also hosts the MultiEmo-Test evaluation set:

```bash
pip install -U huggingface_hub
hf download ICTNLP/HybridEmo --local-dir pretrained_models/HybridEmo
```

HybridEmo takes three inputs:

- text to synthesize;
- a natural-language emotion instruction;
- a prompt audio file that provides the target speaker timbre.

### 1) Emotion Trajectory

For emotion trajectory, describe how the emotions should evolve sequentially over the utterance:

```bash
python inference.py \
  --model-dir pretrained_models/HybridEmo \
  --prompt-audio /path/to/prompt.wav \
  --instruction "Start with a happy tone, then gradually transition into a fearful tone." \
  --text "I finally reached the top of the mountain, but looking over the edge made my heart race." \
  --output outputs/trajectory.wav
```

### 2) Emotion Blending

For emotion blending, describe the same emotions as occurring simultaneously throughout the utterance:

```bash
python inference.py \
  --model-dir pretrained_models/HybridEmo \
  --prompt-audio /path/to/prompt.wav \
  --instruction "Blend happiness and fear simultaneously throughout the utterance." \
  --text "I finally reached the top of the mountain, but looking over the edge made my heart race." \
  --output outputs/blending.wav
```

By default, the script looks for CosyVoice at `third_party/CosyVoice`. Use `--cosyvoice-dir` if it is installed elsewhere.

## 📖 Citation

If you use HybridEmo in your research, please cite our paper:

```bibtex
@misc{zhou2026sequentialtrajectoriessimultaneousblending,
  title={Sequential Trajectories and Simultaneous Blending: Multi-Emotion Modeling for Instruction-Following TTS},
  author={Yan Zhou and Yun Hong and Yang Feng},
  year={2026},
  eprint={2608.30325},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2608.30325},
}
```

## ✉️ Contact

If you have questions, please contact: `zhouyan23z@ict.ac.cn`.
