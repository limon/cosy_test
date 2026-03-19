import argparse
import sys
from pathlib import Path

import torchaudio

sys.path.append("third_party/Matcha-TTS")

from cosyvoice.cli.cosyvoice import AutoModel
from huggingface_hub import snapshot_download


INSTRUCT_PROMPT_TEMPLATE = "You are a helpful assistant. {style} <|endofprompt|>"


def ensure_model_dir(local_dir: str, repo_id: str) -> str:
    if Path(local_dir).exists():
        return local_dir
    snapshot_download(repo_id, local_dir=local_dir)
    return local_dir


def load_prompt_text(prompt_text_path: Path) -> str:
    return prompt_text_path.read_text(encoding="utf-8").strip()


def save_outputs(results, output_dir: Path, output_prefix: str, sample_rate: int) -> None:
    for i, result in enumerate(results):
        output_path = output_dir / f"{output_prefix}_{i}.wav"
        torchaudio.save(str(output_path), result["tts_speech"], sample_rate)
        print(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CosyVoice3 zero-shot and/or instruct2 tests with the mulan narration prompt.")
    parser.add_argument(
        "--mode",
        choices=["zero_shot", "instruct2", "both"],
        required=True,
        help="Select which synthesis entrypoint to run.",
    )
    parser.add_argument("--prompt-wav", default="asset/mulan_narration.wav", help="Reference prompt wav path.")
    parser.add_argument(
        "--prompt-text",
        "--prompt-text-file",
        dest="prompt_text_file",
        default="asset/mulan_narration.txt",
        help="Reference prompt text file path.",
    )
    parser.add_argument("--text", required=True, help="Target text to synthesize.")
    parser.add_argument("--instruct-style", help="Style fragment inserted into the fixed instruct2 prompt template.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated audio.")
    parser.add_argument("--output-prefix", required=True, help="Output filename prefix.")
    args = parser.parse_args()

    if args.mode in ("instruct2", "both") and not args.instruct_style:
        parser.error("--instruct-style is required when --mode is instruct2 or both")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_wav = Path(args.prompt_wav)
    prompt_text = ""
    if args.mode in ("zero_shot", "both"):
        prompt_text = load_prompt_text(Path(args.prompt_text_file))

    cosyvoice = AutoModel(
        model_dir=ensure_model_dir(
            "pretrained_models/Fun-CosyVoice3-0.5B",
            "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        )
    )

    if args.mode in ("zero_shot", "both"):
        save_outputs(
            cosyvoice.inference_zero_shot(
                args.text,
                f"You are a helpful assistant.<|endofprompt|>{prompt_text}",
                str(prompt_wav),
                stream=False,
            ),
            output_dir,
            f"{args.output_prefix}_zero_shot",
            cosyvoice.sample_rate,
        )
    if args.mode in ("instruct2", "both"):
        save_outputs(
            cosyvoice.inference_instruct2(
                args.text,
                INSTRUCT_PROMPT_TEMPLATE.format(style=args.instruct_style),
                str(prompt_wav),
                stream=False,
            ),
            output_dir,
            f"{args.output_prefix}_instruct2",
            cosyvoice.sample_rate,
        )


if __name__ == "__main__":
    main()
