import argparse
import json
import os
from collections import defaultdict

import numpy as np

EVAL_CLASSES = {"person", "vehicle"}

DEFAULT_JSONL_PATH = os.environ.get("SGEO_MAP_JSONL", "")


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def calculate_ap(recalls, precisions):
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


def is_valid_bbox(box):
    return (
        isinstance(box, list)
        and len(box) >= 4
        and all(isinstance(v, (int, float)) for v in box[:4])
    )


def load_predictions_and_gts(jsonl_path):
    all_gts = defaultdict(lambda: defaultdict(list))
    all_preds = []
    all_classes = set()

    num_lines = 0
    num_error_lines = 0
    num_invalid_pred_items = 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            num_lines += 1
            data = json.loads(line)

            if "error" in data:
                num_error_lines += 1
                continue

            img_id = data.get("id")
            if img_id is None:
                continue

            for gt_obj in data.get("ground_truth_objects", []):
                class_name = gt_obj["name"]
                if class_name not in EVAL_CLASSES:
                    continue
                bbox = gt_obj["bbox"]
                if not is_valid_bbox(bbox):
                    continue
                all_gts[class_name][img_id].append({"bbox": bbox[:4], "matched": False})
                all_classes.add(class_name)

            predictions_dict = data.get("predictions", {})
            for class_name, preds in predictions_dict.items():
                if class_name not in EVAL_CLASSES:
                    continue
                all_classes.add(class_name)
                for pred in preds:
                    if not isinstance(pred, list):
                        num_invalid_pred_items += 1
                        continue
                    if len(pred) == 5 and is_valid_bbox(pred[:4]):
                        bbox = pred[:4]
                        score = pred[4]
                    elif len(pred) == 4 and is_valid_bbox(pred):
                        bbox = pred
                        score = 1.0
                    else:
                        # Skip points or malformed predictions for detection mAP.
                        num_invalid_pred_items += 1
                        continue

                    all_preds.append(
                        {
                            "image_id": img_id,
                            "class_name": class_name,
                            "bbox": bbox,
                            "score": float(score),
                        }
                    )

    summary = {
        "num_lines": num_lines,
        "num_error_lines": num_error_lines,
        "num_invalid_pred_items": num_invalid_pred_items,
        "num_classes": len(all_classes),
        "num_predictions": len(all_preds),
        "num_ground_truth_boxes": sum(
            len(gts_in_image)
            for class_gts in all_gts.values()
            for gts_in_image in class_gts.values()
        ),
    }
    return all_gts, all_preds, all_classes, summary


def evaluate_map50(jsonl_path, iou_threshold=0.50, verbose=True):
    all_gts, all_preds, all_classes, summary = load_predictions_and_gts(jsonl_path)

    ap_per_class = {}

    for class_name in sorted(all_classes):
        class_preds = [p for p in all_preds if p["class_name"] == class_name]
        class_preds.sort(key=lambda x: x["score"], reverse=True)

        total_gts = sum(len(gts) for gts in all_gts[class_name].values())

        if total_gts == 0:
            if len(class_preds) > 0:
                ap_per_class[class_name] = 0.0
            continue

        if len(class_preds) == 0:
            ap_per_class[class_name] = 0.0
            continue

        tp = np.zeros(len(class_preds))
        fp = np.zeros(len(class_preds))

        for img_id in all_gts[class_name]:
            for gt in all_gts[class_name][img_id]:
                gt["matched"] = False

        for pred_idx, pred in enumerate(class_preds):
            img_id = pred["image_id"]
            pred_bbox = pred["bbox"]
            gts_in_image = all_gts[class_name].get(img_id, [])

            best_iou = -1.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gts_in_image):
                iou = calculate_iou(pred_bbox, gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                if not gts_in_image[best_gt_idx]["matched"]:
                    tp[pred_idx] = 1.0
                    gts_in_image[best_gt_idx]["matched"] = True
                else:
                    fp[pred_idx] = 1.0
            else:
                fp[pred_idx] = 1.0

        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-16)
        recalls = tp_cumsum / total_gts
        ap_per_class[class_name] = calculate_ap(recalls, precisions)

    mean_ap = sum(ap_per_class.values()) / len(ap_per_class) if ap_per_class else 0.0

    if verbose:
        print("------ Evaluation Results (mAP@50) ------")
        print(f"Input JSONL: {jsonl_path}")
        print(
            "Summary: "
            f"lines={summary['num_lines']}, "
            f"errors={summary['num_error_lines']}, "
            f"invalid_pred_items={summary['num_invalid_pred_items']}, "
            f"classes={summary['num_classes']}, "
            f"gt_boxes={summary['num_ground_truth_boxes']}, "
            f"pred_boxes={summary['num_predictions']}"
        )
        for class_name, ap in sorted(ap_per_class.items()):
            print(f"Class: {class_name:<15} | AP@50: {ap:.4f}")
        print("-" * 41)
        print(f"mAP@50: {mean_ap:.4f}")

    return mean_ap


def parse_args():
    parser = argparse.ArgumentParser(description="Compute mAP@50 from LocateAnything RGB-T evaluation jsonl.")
    parser.add_argument(
        "jsonl_path",
        nargs="?",
        default=DEFAULT_JSONL_PATH,
        help="Merged or chunked evaluation jsonl path.",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.jsonl_path:
        raise SystemExit("请给出评测 jsonl 路径, 或设置环境变量 SGEO_MAP_JSONL")
    evaluate_map50(args.jsonl_path, iou_threshold=args.iou_threshold, verbose=True)
