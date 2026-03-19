import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import torchaudio

import sys

sys.path.append("third_party/Matcha-TTS")

from cosyvoice.cli.cosyvoice import AutoModel
from huggingface_hub import snapshot_download


PROMPT_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def ensure_model_dir(local_dir: str, repo_id: str) -> str:
    if Path(local_dir).exists():
        return local_dir
    snapshot_download(repo_id, local_dir=local_dir)
    return local_dir


def load_manifest(manifest_path: Path) -> list[dict]:
    items = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        utt, prompt_text, prompt_wav, target_text = line.split("|", 3)
        wav_path = Path(prompt_wav)
        if not wav_path.is_absolute():
            wav_path = (manifest_path.parent / wav_path).resolve()
        items.append(
            {
                "utt": utt,
                "reference_text": prompt_text,
                "audio_filepath": str(wav_path),
                "target_text": target_text,
            }
        )
    return items


def partition_round_robin(items: list[dict], num_parts: int) -> list[list[dict]]:
    parts = [[] for _ in range(num_parts)]
    for index, item in enumerate(items):
        parts[index % num_parts].append(item)
    return [part for part in parts if part]


def run_items(items: list[dict], output_dir: str) -> dict:
    cosyvoice = AutoModel(
        model_dir=ensure_model_dir(
            "pretrained_models/Fun-CosyVoice3-0.5B",
            "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        )
    )
    sample_rate = cosyvoice.sample_rate
    total_audio_seconds = 0.0
    per_item = []
    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    start = time.time()
    for item in items:
        synth_start = time.time()
        results = list(
            cosyvoice.inference_zero_shot(
                item["target_text"],
                f"{PROMPT_PREFIX}{item['reference_text']}",
                item["audio_filepath"],
                stream=False,
            )
        )
        synth_wall = time.time() - synth_start
        for index, result in enumerate(results):
            audio_seconds = result["tts_speech"].shape[-1] / sample_rate
            total_audio_seconds += audio_seconds
            output_path = output_base / f"{item['utt']}_{index}.wav"
            torchaudio.save(str(output_path), result["tts_speech"], sample_rate)
            per_item.append(
                {
                    "utt": item["utt"],
                    "output_path": str(output_path),
                    "audio_seconds": audio_seconds,
                    "wall_seconds": synth_wall,
                }
            )
    wall_seconds = time.time() - start
    return {
        "count": len(items),
        "wall_seconds": wall_seconds,
        "audio_seconds": total_audio_seconds,
        "rtf": wall_seconds / total_audio_seconds if total_audio_seconds else None,
        "items": per_item,
    }


def worker_main(items: list[dict], output_dir: str, ready_queue, start_event, result_queue) -> None:
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/nix-cache")
    cosyvoice = AutoModel(
        model_dir=ensure_model_dir(
            "pretrained_models/Fun-CosyVoice3-0.5B",
            "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        )
    )
    ready_queue.put(True)
    start_event.wait()

    sample_rate = cosyvoice.sample_rate
    total_audio_seconds = 0.0
    per_item = []
    output_base = Path(output_dir)
    output_base.mkdir(parents=True, exist_ok=True)

    worker_start = time.time()
    for item in items:
        synth_start = time.time()
        results = list(
            cosyvoice.inference_zero_shot(
                item["target_text"],
                f"{PROMPT_PREFIX}{item['reference_text']}",
                item["audio_filepath"],
                stream=False,
            )
        )
        synth_wall = time.time() - synth_start
        for index, result in enumerate(results):
            audio_seconds = result["tts_speech"].shape[-1] / sample_rate
            total_audio_seconds += audio_seconds
            output_path = output_base / f"{item['utt']}_{index}.wav"
            torchaudio.save(str(output_path), result["tts_speech"], sample_rate)
            per_item.append(
                {
                    "utt": item["utt"],
                    "output_path": str(output_path),
                    "audio_seconds": audio_seconds,
                    "wall_seconds": synth_wall,
                }
            )

    result_queue.put(
        {
            "count": len(items),
            "wall_seconds": time.time() - worker_start,
            "audio_seconds": total_audio_seconds,
            "items": per_item,
        }
    )


def run_concurrent(items: list[dict], output_dir: str, concurrency: int) -> dict:
    ctx = mp.get_context("spawn")
    ready_queue = ctx.Queue()
    result_queue = ctx.Queue()
    start_event = ctx.Event()
    workers = []

    for worker_index, worker_items in enumerate(partition_round_robin(items, concurrency)):
        worker_output_dir = str(Path(output_dir) / f"worker_{worker_index}")
        process = ctx.Process(
            target=worker_main,
            args=(worker_items, worker_output_dir, ready_queue, start_event, result_queue),
        )
        process.start()
        workers.append(process)

    for _ in workers:
        ready_queue.get()

    start = time.time()
    start_event.set()

    worker_results = [result_queue.get() for _ in workers]
    wall_seconds = time.time() - start

    for process in workers:
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"worker exited with code {process.exitcode}")

    total_audio_seconds = sum(result["audio_seconds"] for result in worker_results)
    all_items = []
    for result in worker_results:
        all_items.extend(result["items"])

    return {
        "count": len(items),
        "wall_seconds": wall_seconds,
        "audio_seconds": total_audio_seconds,
        "rtf": wall_seconds / total_audio_seconds if total_audio_seconds else None,
        "workers": worker_results,
        "items": all_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local CosyVoice3 zero-shot synthesis.")
    parser.add_argument("--manifest-path", required=True, help="Manifest in utt|prompt_text|prompt_wav|target_text format.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated audio.")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of local worker processes to run.")
    parser.add_argument("--summary-json", help="Optional path to save JSON summary.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest_path).resolve()
    items = load_manifest(manifest_path)

    if args.concurrency == 1:
        summary = run_items(items, args.output_dir)
    else:
        summary = run_concurrent(items, args.output_dir, args.concurrency)

    summary["manifest_path"] = str(manifest_path)
    summary["concurrency"] = args.concurrency
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
