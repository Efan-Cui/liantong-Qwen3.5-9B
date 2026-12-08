#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DET_PROMPT = (
    "<image>\n"
    "Perform object detection. Return all objects with class labels and "
    "bounding boxes. Bounding boxes must use normalized coordinates in "
    "[0, 1000]. Return JSON only."
)

CLS_PROMPT = (
    "<image>\n"
    "Classify the object in the image. Return JSON only."
)


def load_classes(path: Path) -> list[str]:
    classes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not classes:
        raise ValueError(f"类别文件为空：{path}")
    if len(classes) != len(set(classes)):
        raise ValueError(f"类别文件存在重复名称：{path}")
    return classes


def collect_images(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise NotADirectoryError(f"图片目录不存在：{image_dir}")
    return sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path_for(image_path: Path, image_dir: Path, label_dir: Path) -> Path:
    relative = image_path.relative_to(image_dir)
    return (label_dir / relative).with_suffix(".txt")


def image_path_for_json(image_path: Path, data_root: Path) -> str:
    try:
        return image_path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return image_path.resolve().as_posix()


def yolo_to_qwen1000(xc: float, yc: float, bw: float, bh: float) -> list[int]:
    values = (xc, yc, bw, bh)
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"YOLO 坐标超出 [0,1]：{values}")
    if bw <= 0.0 or bh <= 0.0:
        raise ValueError(f"YOLO 宽高必须大于 0：{values}")

    raw = (
        round((xc - bw / 2.0) * 1000),
        round((yc - bh / 2.0) * 1000),
        round((xc + bw / 2.0) * 1000),
        round((yc + bh / 2.0) * 1000),
    )
    x1, y1, x2, y2 = [max(0, min(1000, value)) for value in raw]
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"转换后检测框无效：{[x1, y1, x2, y2]}")
    return [x1, y1, x2, y2]


def parse_detection_label(path: Path, classes: list[str]) -> list[dict]:
    # 仅显式空 TXT 代表负样本；缺失标注必须报错。
    if not path.exists():
        raise FileNotFoundError(f"Missing detection label: {path}")

    objects = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"检测标注字段数不是 5：{path}:{line_number} -> {line}")
        try:
            class_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"检测标注无法解析：{path}:{line_number} -> {line}") from exc
        if not 0 <= class_id < len(classes):
            raise ValueError(f"类别 ID 越界：{path}:{line_number} -> {class_id}")
        objects.append({
            "label": classes[class_id],
            "bbox_2d": yolo_to_qwen1000(xc, yc, bw, bh),
        })
    return objects


def parse_classification_label(path: Path, classes: list[str]) -> str:
    if not path.exists():
        raise FileNotFoundError(f"分类标签不存在：{path}")
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise ValueError(f"分类标签为空：{path}")
    if "\n" in value:
        raise ValueError(f"分类标签必须为单行：{path}")

    try:
        class_id = int(value)
    except ValueError:
        if value not in classes:
            raise ValueError(f"未知分类名称：{path} -> {value}")
        return value

    if not 0 <= class_id < len(classes):
        raise ValueError(f"分类 ID 越界：{path} -> {class_id}")
    return classes[class_id]


def make_record(image: str, prompt: str, answer) -> dict:
    return {
        "image": image,
        "conversations": [
            {"from": "human", "value": prompt},
            {
                "from": "gpt",
                "value": json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
            },
        ],
    }


def write_jsonl(records: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_detection(args, classes: list[str], images: list[Path]):
    records = []
    class_counts = Counter()
    empty_count = 0
    missing_label_count = 0

    for image_path in images:
        label_path = label_path_for(image_path, args.images, args.labels)
        if not label_path.exists():
            missing_label_count += 1
        objects = parse_detection_label(label_path, classes)
        if not objects:
            empty_count += 1
        class_counts.update(obj["label"] for obj in objects)
        records.append(make_record(
            image_path_for_json(image_path, args.data_root),
            DET_PROMPT,
            objects,
        ))

    return records, {
        "task": "detection",
        "images": len(images),
        "empty_images": empty_count,
        "missing_label_files_treated_as_negative": missing_label_count,
        "objects": sum(class_counts.values()),
        "class_counts": dict(sorted(class_counts.items())),
    }


def build_classification(args, classes: list[str], images: list[Path]):
    records = []
    class_counts = Counter()
    for image_path in images:
        label_path = label_path_for(image_path, args.images, args.labels)
        label = parse_classification_label(label_path, classes)
        class_counts[label] += 1
        records.append(make_record(
            image_path_for_json(image_path, args.data_root),
            CLS_PROMPT,
            {"label": label},
        ))

    return records, {
        "task": "classification",
        "images": len(images),
        "class_counts": dict(sorted(class_counts.items())),
    }


def validate_records(records: list[dict]) -> None:
    seen_images = set()
    for index, record in enumerate(records, start=1):
        image = record["image"]
        if image in seen_images:
            raise ValueError(f"同一输出文件出现重复图片：{image}")
        seen_images.add(image)
        conversations = record.get("conversations", [])
        if len(conversations) != 2:
            raise ValueError(f"第 {index} 条样本 conversations 数量错误")
        json.loads(conversations[1]["value"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("detection", "classification"), required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    classes = load_classes(args.classes)
    images = collect_images(args.images)
    if not images:
        raise ValueError(f"未找到图片：{args.images}")

    if args.task == "detection":
        records, report = build_detection(args, classes, images)
    else:
        records, report = build_classification(args, classes, images)

    validate_records(records)
    write_jsonl(records, args.output)

    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"已生成：{args.output}")
    print(f"统计报告：{report_path}")


if __name__ == "__main__":
    main()

# Data preparation utilities are grouped in tools/data_build.
