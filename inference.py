#!/usr/bin/env python3
"""Minimal inference script for HybridEmo."""

import argparse
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Synthesize speech with HybridEmo.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to the downloaded HybridEmo model directory.",
    )
    parser.add_argument(
        "--cosyvoice-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "third_party" / "CosyVoice",
        help="Path to the cloned CosyVoice repository.",
    )
    parser.add_argument("--text", required=True, help="Text to synthesize.")
    parser.add_argument(
        "--instruction",
        required=True,
        help="Natural-language instruction describing the target emotion(s).",
    )
    parser.add_argument(
        "--prompt-audio",
        type=Path,
        required=True,
        help="Reference audio that provides the target speaker timbre.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output.wav"),
        help="Output WAV path (default: output.wav).",
    )
    return parser.parse_args()


def add_cosyvoice_to_path(cosyvoice_dir: Path):
    cosyvoice_dir = cosyvoice_dir.expanduser().resolve()
    matcha_dir = cosyvoice_dir / "third_party" / "Matcha-TTS"
    if not (cosyvoice_dir / "cosyvoice").is_dir():
        raise FileNotFoundError(
            f"CosyVoice was not found at {cosyvoice_dir}. "
            "Clone it as described in README.md or pass --cosyvoice-dir."
        )
    sys.path.insert(0, str(cosyvoice_dir))
    sys.path.insert(0, str(matcha_dir))


def main():
    args = parse_args()
    add_cosyvoice_to_path(args.cosyvoice_dir)

    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel

    model_dir = args.model_dir.expanduser().resolve()
    prompt_audio = args.prompt_audio.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    if not prompt_audio.is_file():
        raise FileNotFoundError(f"Prompt audio not found: {prompt_audio}")

    model = AutoModel(model_dir=str(model_dir))
    full_instruction = (
        f"You are a helpful assistant. {args.instruction}<|endofprompt|>"
    )

    chunks = []
    for result in model.inference_instruct2(
        args.text,
        full_instruction,
        str(prompt_audio),
        stream=False,
    ):
        chunks.append(result["tts_speech"])

    if not chunks:
        raise RuntimeError("HybridEmo returned no audio.")

    speech = torch.cat(chunks, dim=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), speech.cpu(), model.sample_rate)
    print(f"Saved synthesized speech to: {output_path}")


if __name__ == "__main__":
    main()
