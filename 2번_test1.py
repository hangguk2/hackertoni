"""GOT-OCR 2.0: 한글+수식 답안의 데이터 준비, LoRA 학습, 추론, 평가."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

HF_MODEL = "stepfun-ai/GOT-OCR-2.0-hf"
SWIFT_MODEL = "stepfun-ai/GOT-OCR2_0"
PROMPT = "<image>이미지를 Markdown과 LaTeX로 전사하라."
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def dataset_pairs(root: Path) -> list[tuple[Path, Path]]:
    image_dir, label_dir = root / "images", root / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise ValueError(f"{root} 아래에 images/와 labels/ 폴더가 모두 필요합니다.")
    images = {p.stem: p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    labels = {p.stem: p for p in label_dir.glob("*.md")}
    only_images, only_labels = sorted(images.keys() - labels.keys()), sorted(labels.keys() - images.keys())
    if only_images or only_labels:
        raise ValueError(
            f"이미지와 라벨 이름이 다릅니다. 라벨 없음={only_images[:10]}, 이미지 없음={only_labels[:10]}"
        )
    if not images:
        raise ValueError(f"{image_dir}에 이미지가 없습니다.")
    return [(images[stem], labels[stem]) for stem in sorted(images)]


def read_writers(path: Path | None, pairs: Sequence[tuple[Path, Path]]) -> dict[str, str]:
    if path is None:
        print("경고: writers.csv가 없어 각 이미지를 다른 작성자로 간주합니다.", file=sys.stderr)
        return {image.name: image.stem for image, _ in pairs}
    result = {}
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"image", "writer_id"}.issubset(reader.fieldnames):
            raise ValueError("writers.csv에는 image,writer_id 열이 필요합니다.")
        for row in reader:
            if row["image"].strip() and row["writer_id"].strip():
                result[row["image"].strip()] = row["writer_id"].strip()
    missing = [image.name for image, _ in pairs if image.name not in result]
    if missing:
        raise ValueError("작성자 ID가 없는 이미지: " + ", ".join(missing[:10]))
    return result


def split_writers(writers: Iterable[str], val_ratio: float, test_ratio: float, seed: int) -> dict[str, str]:
    values = sorted(set(writers), key=lambda x: hashlib.sha256(f"{seed}:{x}".encode()).digest())
    count = len(values)
    n_test, n_val = round(count * test_ratio), round(count * val_ratio)
    if test_ratio and count >= 3:
        n_test = max(1, n_test)
    if val_ratio and count - n_test >= 2:
        n_val = max(1, n_val)
    while n_test + n_val >= count and (n_test or n_val):
        if n_val >= n_test and n_val:
            n_val -= 1
        else:
            n_test -= 1
    return {
        writer: "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for i, writer in enumerate(values)
    }


def prepare(args: argparse.Namespace) -> None:
    pairs = dataset_pairs(args.dataset.resolve())
    writer_by_image = read_writers(args.writers_csv, pairs)
    split_by_writer = split_writers(writer_by_image.values(), args.val_ratio, args.test_ratio, args.seed)
    rows: dict[str, list[dict]] = defaultdict(list)
    manifest = []
    for image, label in pairs:
        response = label.read_text(encoding="utf-8").strip()
        if not response:
            raise ValueError(f"빈 라벨: {label}")
        writer = writer_by_image[image.name]
        split = split_by_writer[writer]
        rows[split].append({"query": PROMPT, "response": response, "images": [str(image.resolve())]})
        manifest.append({"image": image.name, "writer_id": writer, "split": split})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        write_jsonl(args.output_dir / f"{split}.jsonl", rows[split])
    with (args.output_dir / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "writer_id", "split"])
        writer.writeheader()
        writer.writerows(manifest)
    sets = {s: {r["writer_id"] for r in manifest if r["split"] == s} for s in ("train", "val", "test")}
    assert not sets["train"] & sets["val"] and not sets["train"] & sets["test"] and not sets["val"] & sets["test"]
    print(f"준비 완료: {args.output_dir.resolve()}")
    for split in ("train", "val", "test"):
        print(f"  {split}: {len(rows[split])}개 / 작성자 {len(sets[split])}명")


def train(args: argparse.Namespace) -> None:
    if not args.train_jsonl.is_file() or not args.val_jsonl.is_file():
        raise FileNotFoundError("train.jsonl 또는 val.jsonl이 없습니다.")
    swift = shutil.which("swift") or "swift"
    command = [swift, "sft", "--model_type", "got-ocr2", "--model_id_or_path", args.model,
               "--sft_type", "lora", "--dataset", str(args.train_jsonl.resolve()),
               "--val_dataset", str(args.val_jsonl.resolve()), "--output_dir", str(args.output_dir.resolve()),
               "--model_max_length", str(args.max_length), "--num_train_epochs", str(args.epochs),
               "--learning_rate", str(args.learning_rate), "--per_device_train_batch_size", str(args.batch_size),
               "--gradient_accumulation_steps", str(args.gradient_accumulation),
               "--gradient_checkpointing", "true", "--bf16", "true", "--logging_steps", "1",
               "--save_steps", str(args.save_steps), "--save_total_limit", "2"]
    command.extend(args.extra_args or [])
    print("실행 명령:\n" + subprocess.list2cmdline(command))
    if args.dry_run:
        return
    if shutil.which("swift") is None:
        raise RuntimeError("ms-swift가 없습니다. `pip install -U ms-swift`로 설치하세요.")
    subprocess.run(command, check=True)


def find_images(inputs: Sequence[Path]) -> list[Path]:
    result = []
    for item in inputs:
        if item.is_dir():
            result += [p for p in item.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        elif item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES:
            result.append(item)
        else:
            raise ValueError(f"이미지 또는 이미지 폴더가 아닙니다: {item}")
    return sorted(set(p.resolve() for p in result))


def infer(args: argparse.Namespace) -> None:
    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError("torch, Pillow, transformers가 필요합니다.") from exc
    images = find_images(args.inputs)
    if not images:
        raise ValueError("처리할 이미지가 없습니다.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"모델 로딩: {args.model} ({device})")
    processor = AutoProcessor.from_pretrained(args.model, use_fast=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto" if device == "cuda" else None, low_cpu_mem_usage=True
    )
    if device == "cpu":
        model.to(device)
    if args.adapter:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("LoRA 어댑터에는 peft가 필요합니다.") from exc
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, image_path in enumerate(images, 1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        options = {"images": image, "return_tensors": "pt", "format": not args.plain,
                   "crop_to_patches": args.multi_crop}
        if args.multi_crop:
            options["max_patches"] = args.max_patches
        inputs = processor(**options).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, do_sample=False, tokenizer=processor.tokenizer,
                                 stop_strings="<|im_end|>", max_new_tokens=args.max_new_tokens)
        text = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        output = args.output_dir / f"{image_path.stem}.md"
        output.write_text(text + "\n", encoding="utf-8")
        print(f"[{index}/{len(images)}] {image_path.name} -> {output}")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def edit_distance(left: str, right: str) -> int:
    if len(left) > len(right):
        left, right = right, left
    previous = list(range(len(left) + 1))
    for row, b in enumerate(right, 1):
        current = [row]
        for column, a in enumerate(left, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (a != b)))
        previous = current
    return previous[-1]


MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\[(.+?)\\\]|\\\((.+?)\\\)", re.S)


def math_text(text: str) -> str:
    formulas = [next(g for g in match.groups() if g is not None) for match in MATH.finditer(text)]
    return re.sub(r"\s+|\\(?:,|;|!|quad|qquad)", "", "\n".join(formulas))


def evaluate(args: argparse.Namespace) -> None:
    totals = {"distance": 0, "chars": 0, "math_distance": 0, "math_chars": 0,
              "math_exact": 0, "math_docs": 0}
    missing, details = [], []
    for image, label in dataset_pairs(args.dataset.resolve()):
        prediction = args.predictions / f"{image.stem}.md"
        if not prediction.is_file():
            missing.append(prediction.name)
            continue
        truth, predicted = normalize(label.read_text(encoding="utf-8")), normalize(prediction.read_text(encoding="utf-8"))
        distance = edit_distance(truth, predicted)
        totals["distance"] += distance
        totals["chars"] += len(truth)
        tm, pm = math_text(truth), math_text(predicted)
        exact = formula_distance = None
        if tm:
            exact, formula_distance = tm == pm, edit_distance(tm, pm)
            totals["math_docs"] += 1
            totals["math_exact"] += int(exact)
            totals["math_distance"] += formula_distance
            totals["math_chars"] += len(tm)
        details.append({"image": image.name, "cer": distance / max(1, len(truth)),
                        "math_exact": exact, "math_edit_distance": formula_distance})
    if missing and not args.allow_missing:
        raise ValueError("예측 파일이 없습니다: " + ", ".join(missing[:10]))
    summary = {"documents": len(details), "missing": len(missing),
               "cer": totals["distance"] / max(1, totals["chars"]),
               "math_documents": totals["math_docs"],
               "math_exact_match": totals["math_exact"] / max(1, totals["math_docs"]),
               "math_normalized_edit_rate": totals["math_distance"] / max(1, totals["math_chars"]),
               "details": details}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"CER: {summary['cer']:.4f}\n수식 exact match: {summary['math_exact_match']:.4f}")
    print(f"수식 edit rate: {summary['math_normalized_edit_rate']:.4f}\n상세 결과: {args.output.resolve()}")


def doctor(_: argparse.Namespace) -> None:
    for package in ("torch", "transformers", "PIL", "peft"):
        print(f"{package}: {'OK' if importlib.util.find_spec(package) else '없음'}")
    print(f"swift: {shutil.which('swift') or '없음'}")
    if importlib.util.find_spec("torch"):
        import torch
        print(f"PyTorch: {torch.__version__}\nCUDA 사용: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="GOT-OCR 2.0 한글+수식 OCR 파이프라인")
    commands = root.add_subparsers(required=True)
    p = commands.add_parser("prepare", help="데이터 검사/작성자 분리/JSONL 생성")
    p.add_argument("dataset", type=Path); p.add_argument("--writers-csv", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("prepared"))
    p.add_argument("--val-ratio", type=float, default=.1); p.add_argument("--test-ratio", type=float, default=.1)
    p.add_argument("--seed", type=int, default=42); p.set_defaults(func=prepare)
    p = commands.add_parser("train", help="ms-swift LoRA 학습")
    p.add_argument("train_jsonl", type=Path); p.add_argument("val_jsonl", type=Path)
    p.add_argument("--model", default=SWIFT_MODEL); p.add_argument("--output-dir", type=Path, default=Path("outputs/got_ocr_korean_lora"))
    p.add_argument("--epochs", type=float, default=3); p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=1); p.add_argument("--gradient-accumulation", type=int, default=8)
    p.add_argument("--max-length", type=int, default=8192); p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--extra-args", nargs=argparse.REMAINDER); p.set_defaults(func=train)
    p = commands.add_parser("infer", help="Markdown+LaTeX OCR")
    p.add_argument("inputs", type=Path, nargs="+"); p.add_argument("--model", default=HF_MODEL); p.add_argument("--adapter", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("predictions")); p.add_argument("--plain", action="store_true")
    p.add_argument("--multi-crop", action="store_true"); p.add_argument("--max-patches", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=4096); p.set_defaults(func=infer)
    p = commands.add_parser("evaluate", help="CER/LaTeX 정확도 평가")
    p.add_argument("dataset", type=Path); p.add_argument("predictions", type=Path)
    p.add_argument("--output", type=Path, default=Path("evaluation.json")); p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(func=evaluate)
    p = commands.add_parser("doctor", help="실행 환경 확인"); p.set_defaults(func=doctor)
    return root


def main() -> int:
    cli = parser(); args = cli.parse_args()
    if hasattr(args, "val_ratio") and (not 0 <= args.val_ratio < 1 or not 0 <= args.test_ratio < 1 or args.val_ratio + args.test_ratio >= 1):
        cli.error("분할 비율은 각각 0 이상이며 합이 1보다 작아야 합니다.")
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
