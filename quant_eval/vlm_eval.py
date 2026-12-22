"""Score BimArt motions with Qwen4, using every frame of each 30 fps render."""

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
FPS = 30


def select_videos(args):
    if args.videos:
        if args.window:
            raise ValueError("--window applies to --input. Pass a single MP4 to --videos to select one clip.")
        path = args.videos
        if path.is_file() and path.suffix.lower() == ".mp4":
            return [path]
        videos = sorted(path.glob("*.mp4"))
        if not videos:
            raise ValueError(f"No MP4 files found in {path}")
        return videos

    # Only score this render request, even if the directory contains older clips.
    with TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "videos.json"
        command = [
            os.environ.get("CONDA_EXE", "conda"), "run", "--no-capture-output", "-n", "bimart_env",
            "python", HERE / "render_motion.py", "--input", args.input, "--out", args.out / "videos",
            "--fps", str(FPS), "--manifest", manifest,
        ]
        if args.window:
            command.extend(["--window", *args.window])
        if args.overwrite:
            command.append("--overwrite")
        subprocess.run(command, check=True)
        return [Path(path) for path in json.loads(manifest.read_text())]


def decode_video(path):
    """Decode exactly one RGB frame per source frame, in presentation order."""
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", path,
    ])
    streams = json.loads(probe)["streams"]
    if not streams:
        raise ValueError(f"No video stream in {path}")
    stream = streams[0]
    if stream["avg_frame_rate"] == "0/0" or Fraction(stream["avg_frame_rate"]) != FPS:
        raise ValueError(f"Expected a {FPS} fps render, got {stream['avg_frame_rate']} in {path}")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", path,
        "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, stream["height"], stream["width"], 3)
    if len(frames) < 2 or len(frames) != int(stream.get("nb_frames", len(frames))):
        raise ValueError(f"Incomplete motion clip in {path} ({len(frames)} decoded frames)")
    return frames.copy()


def load_processor(model):
    # Qwen4 ships a compatible Jinja template alongside its custom Python tokenizer.
    from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    tokenizer = AutoTokenizer.from_pretrained(model, subfolder="tokenizer-compat")
    return Qwen3VLProcessor(
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
        image_processor=Qwen2VLImageProcessor.from_pretrained(model),
        video_processor=Qwen3VLVideoProcessor.from_pretrained(model, cap_pixels_per_frame=True),
    )


def prepare_inputs(processor, path, prompt):
    frames = decode_video(path)
    count = len(frames)
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    text = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort="off",
    )
    # Predecoded frames bypass the default 2 fps sampler. Supply the original
    # indices and rate so the processor also builds the correct timestamp tokens.
    metadata = {"total_num_frames": count, "fps": FPS, "frames_indices": list(range(count))}
    inputs = processor(
        text=text, videos=[frames], video_metadata=[metadata], do_sample_frames=False, return_tensors="pt",
    )
    # The vision encoder groups consecutive frames and pads the last group if needed.
    patch = processor.video_processor.temporal_patch_size
    groups = int(inputs["video_grid_thw"][0, 0])
    if groups != (count + patch - 1) // patch:
        raise ValueError(f"{path}: {count} frames became {groups} temporal groups of size {patch}")
    print(f"  {count} frames at {FPS} fps, {groups} temporal groups, {inputs['input_ids'].shape[1]} tokens")
    return inputs, count


def load_model(checkpoint):
    import torch
    from transformers import Qwen4MoeForConditionalGeneration

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("FP8 scoring requires a CUDA GPU with compute capability 8.9 or higher.")
    return Qwen4MoeForConditionalGeneration.from_pretrained(
        checkpoint, device_map="cuda", dtype=torch.bfloat16,
    ).eval()


def generate(model, processor, inputs):
    import torch

    with torch.inference_mode():
        output = model.generate(**inputs.to(model.device), do_sample=False, max_new_tokens=512)
    answer = output[0, inputs["input_ids"].shape[1]:]
    return processor.tokenizer.decode(answer, skip_special_tokens=True).strip()


def parse_rating(response):
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    rating = json.loads(text)
    if not isinstance(rating, dict) or set(rating) != {"overall_score", "evidence"}:
        raise ValueError("Expected only overall_score and evidence")
    score = rating["overall_score"]
    if score is not None and (type(score) is not int or not 1 <= score <= 5):
        raise ValueError("Expected an integer from 1 to 5 or null for overall_score")
    if not isinstance(rating["evidence"], str) or not rating["evidence"].strip():
        raise ValueError("Missing evidence for the overall score")
    return rating


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def summarize(results):
    scores = [score for score in results.values() if score is not None]
    return {
        "mean_overall_score": sum(scores) / len(scores) if scores else None,
        "count": len(scores),
        "unobservable": len(results) - len(scores),
    }


def evaluate(args):
    prompt = args.prompt.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("The evaluation prompt is empty")
    videos = select_videos(args)
    settings = {"model": args.model, "prompt": prompt, "fps": FPS}
    results, failures = {}, {}
    processor = model = None
    for i, path in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {path}", flush=True)
        destination = args.out / "scores" / f"{path.stem}.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not args.check and not args.overwrite and destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            if saved.get("settings") == settings and saved.get("video_sha256") == digest and "overall_score" in saved:
                results[path.name] = saved["overall_score"]
                print("  Reusing overall score")
                continue

        if processor is None:
            processor = load_processor(args.model)
        inputs, count = prepare_inputs(processor, path, prompt)
        if args.check:
            continue
        if model is None:
            model = load_model(args.model)
        response = generate(model, processor, inputs)
        record = {"video": str(path), "video_sha256": digest, "frames": count, "settings": settings}
        try:
            record.update(parse_rating(response))
            results[path.name] = record["overall_score"]
        except ValueError as exc:
            record["error"] = failures[path.name] = str(exc)
            record["response"] = response
            print(f"  Invalid response saved to {destination}: {exc}", file=sys.stderr)
        write_json(destination, record)

    if args.check:
        print("Preprocessing succeeded. No model weights loaded or scores written.")
        return
    summary = {
        "settings": settings, "scores": results, "failed": failures,
        "metrics": summarize(results),
    }
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary["metrics"], indent=2))
    if failures:
        raise ValueError(f"{len(failures)} invalid responses. See {args.out / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Trusted *_kp.npy file or directory to render in bimart_env")
    source.add_argument("--videos", type=Path, help="Existing 30 fps MP4 file or directory, skipping rendering")
    parser.add_argument("--window", nargs="+", help="Window IDs to render from an input directory (all runs)")
    parser.add_argument("--out", type=Path, required=True, help="Directory for videos, scores and summary.json")
    parser.add_argument("--model", default=MODEL, help="Qwen4 MoE repository or local checkpoint (default %(default)s)")
    parser.add_argument("--prompt", type=Path, default=HERE / "motion_prompt.txt", help="Rubric with the same JSON schema")
    parser.add_argument("--overwrite", action="store_true", help="Recompute scores and, with --input, re-render MP4s")
    parser.add_argument("--check", action="store_true", help="Check video preprocessing without loading model weights")
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
