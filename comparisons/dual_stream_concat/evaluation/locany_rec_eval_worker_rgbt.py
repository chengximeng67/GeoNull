#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import traceback

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from inference_compat import (
    apply_chat_template,
    build_generate_kwargs,
    decode_generation_output,
    prepare_generation_inputs,
    process_vision_info,
)


DEFAULT_QUESTION_PREFIX = (
    # 路线 B (双进单出): 文本单槽位 <image-1> (可见光), 红外图仍随 content
    # 传入 (无占位符), 由 ViT 内部完成物理融合后单流交付 LLM
    "<image-1>\n"
    "Locate a single instance that matches the following description: "
)

# 双进双出 (Route A, checkpoint vision_config.single_stream_exit=False):
# TIR token 不销毁, 全量交付 LLM, 文本需双槽位 (<image-1> + <image-2>)
DUAL_QUESTION_PREFIX = (
    "<image-1>\n<image-2>\n"
    "Locate a single instance that matches the following description: "
)


def parse_args():
    parser = argparse.ArgumentParser(description="LocateAnything RGB-T REC chunked evaluation worker.")
    parser.add_argument("--cuda-devices", type=str, default="0")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--visible-folder", type=str, required=True)
    parser.add_argument("--thermal-folder", type=str, required=True)
    parser.add_argument("--annotation-file", type=str, required=True)
    parser.add_argument("--num-chunks", type=int, required=True)
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--base-output-dir", type=str, required=True)
    parser.add_argument("--final-name", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--generation-mode", type=str, default="hybrid", choices=["fast", "slow", "hybrid"])
    parser.add_argument("--question-prefix", type=str, default=DEFAULT_QUESTION_PREFIX)
    return parser.parse_args()


def resolve_device(cuda_devices_arg):
    if not torch.cuda.is_available():
        return "cpu"

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_devices:
        return "cuda:0"

    first_gpu = str(cuda_devices_arg).split(",")[0].strip()
    if first_gpu.isdigit():
        return f"cuda:{first_gpu}"
    return "cuda:0"


def load_rec_data(annotation_file, visible_folder, thermal_folder):
    data_list = []
    with open(annotation_file, "r", encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            image_id = str(record["image_id"])
            # 新版 RGB-T-REC 源用 bbox_id; 兼容旧版 task_id / image_id 兜底
            sample_id = record.get("task_id") or record.get("bbox_id") or image_id
            visible_path = None
            thermal_path = None
            for ext in (".jpg", ".png", ".jpeg", ".bmp", ".tiff"):
                visible_candidate = os.path.join(visible_folder, image_id + ext)
                thermal_candidate = os.path.join(thermal_folder, image_id + ext)
                if os.path.exists(visible_candidate) and os.path.exists(thermal_candidate):
                    visible_path = visible_candidate
                    thermal_path = thermal_candidate
                    break
            if visible_path is None or thermal_path is None:
                continue
            data_list.append(
                {
                    "id": sample_id,
                    "image_id": image_id,
                    "visible_image": visible_path,
                    "thermal_image": thermal_path,
                    "expression": record["expression"],
                    "record": record,
                }
            )
    return data_list


class InferenceDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]


def collate_fn_simple(batch):
    return batch


def parse_bbox_with_labels(text):
    import re

    results = []
    ref_pattern = r"<ref>([^<]+)</ref>((?:<box>.*?</box>)+)"
    point_pattern = (
        r"<box>\s*<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
        r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*</box>"
    )
    box_pattern = (
        r"<box>\s*<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
        r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
        r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
        r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*</box>"
    )

    for category, boxes_str in re.findall(ref_pattern, text):
        for match in re.findall(point_pattern, boxes_str):
            try:
                x, y = map(float, match)
                results.append((category, [x, y], True))
            except Exception:
                continue
        for match in re.findall(box_pattern, boxes_str):
            try:
                x1, y1, x2, y2 = map(float, match)
                results.append((category, [x1, y1, x2, y2], False))
            except Exception:
                continue
    return results


def convert_normalized_bbox_to_absolute(nor_bbox, img_size):
    w, h = img_size
    x1, y1, x2, y2 = nor_bbox
    x1 = max(0, min(x1 * w / 1000, w - 1))
    y1 = max(0, min(y1 * h / 1000, h - 1))
    x2 = max(0, min(x2 * w / 1000, w - 1))
    y2 = max(0, min(y2 * h / 1000, h - 1))
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def parse_prediction(text, w, h):
    result = {}
    for category, coords, is_point in parse_bbox_with_labels(text):
        if is_point:
            continue
        result.setdefault(category, [])
        result[category].append(convert_normalized_bbox_to_absolute(coords, (w, h)))
    return result


def keep_only_first_box(predictions):
    for category, boxes in predictions.items():
        if boxes and len(boxes[0]) == 4:
            return {category: [boxes[0]]}
    return {}


class LocateAnythingRGBTWorker:
    def __init__(self, model_path, device="cuda", generation_mode="hybrid", question_prefix=DEFAULT_QUESTION_PREFIX):
        self.device = device
        self.generation_mode = generation_mode
        self.question_prefix = question_prefix
        # 本环境无 magi_attention; config.json 的 "magi" 会被 Qwen2DecoderLayer
        # 回退为 flash_attention_2, 而 MTP 生成掩码不支持 FA2 (NotImplementedError)
        # → 语言模型侧显式定为 sdpa (视觉主干保持 FA2 变长核)
        from transformers import AutoConfig
        _config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        if hasattr(_config, "text_config"):
            _config.text_config._attn_implementation = "sdpa"
        # 槽位模式自动跟随 checkpoint config:
        #   single_stream_exit=True  → 路线 B 单槽位 (<image-1>)
        #   single_stream_exit=False → 双进双出双槽位 (<image-1>\n<image-2>)
        self.single_stream = bool(getattr(getattr(_config, "vision_config", None),
                                          "single_stream_exit", False))
        if question_prefix == DEFAULT_QUESTION_PREFIX and not self.single_stream:
            question_prefix = DUAL_QUESTION_PREFIX
        self.question_prefix = question_prefix
        self.model = AutoModel.from_pretrained(
            model_path,
            config=_config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).to(device)
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=True,
        )
        if hasattr(self.processor, "tokenizer"):
            try:
                self.processor.tokenizer.padding_side = "left"
            except Exception:
                pass
        self.model.eval()

    def build_messages(self, visible_image, thermal_image, expression):
        user_text = f"{self.question_prefix}{expression}".strip()
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": visible_image},
                    {"type": "image", "image": thermal_image},
                    {"type": "text", "text": user_text},
                ],
            }
        ], user_text

    @torch.inference_mode()
    def generate(self, visible_image, thermal_image, expression, max_new_tokens=4096):
        messages, question = self.build_messages(visible_image, thermal_image, expression)
        text_list = [apply_chat_template(self.processor, messages, single_stream=self.single_stream)]
        image_inputs, video_inputs = process_vision_info(self.processor, messages)
        processor_inputs = self.processor(
            text=text_list,
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            single_stream=self.single_stream,
            padding=True,
        )
        prepared_inputs = prepare_generation_inputs(processor_inputs, self.device)
        generate_kwargs = build_generate_kwargs(
            prepared_inputs,
            self.processor,
            generation_mode=self.generation_mode,
            max_new_tokens=max_new_tokens,
            include_eos_token=True,
        )
        raw_output = self.model.generate(**generate_kwargs)
        output_text = decode_generation_output(raw_output, prepared_inputs["input_ids"], self.processor)
        return output_text, question


def main():
    args = parse_args()

    if args.num_chunks <= 0:
        raise ValueError("num_chunks must be positive.")
    if not (0 <= args.chunk_index < args.num_chunks):
        raise ValueError(f"chunk_index must be in [0, {args.num_chunks - 1}]")

    output_filename = f"{args.final_name}_chunk_{args.chunk_index}_of_{args.num_chunks}.jsonl"
    output_jsonl = os.path.join(args.base_output_dir, output_filename)
    os.makedirs(args.base_output_dir, exist_ok=True)

    all_data = load_rec_data(args.annotation_file, args.visible_folder, args.thermal_folder)
    total_files_count = len(all_data)
    if total_files_count == 0:
        print("No matched REC visible/thermal pairs found.")
        return

    start_index = (args.chunk_index * total_files_count) // args.num_chunks
    end_index = ((args.chunk_index + 1) * total_files_count) // args.num_chunks
    ideal_chunk_files = all_data[start_index:end_index]

    processed_ids = set()
    if os.path.exists(output_jsonl):
        with open(output_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    if "id" in data:
                        processed_ids.add(data["id"])
                except json.JSONDecodeError:
                    continue

    files_to_process = [d for d in ideal_chunk_files if d["id"] not in processed_ids]
    if not files_to_process:
        print("No new files to process for this chunk.")
        return

    device = resolve_device(args.cuda_devices)
    print(
        f"[WorkerInit] cuda_devices_arg={args.cuda_devices}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}, "
        f"resolved_device={device}, torch.cuda.device_count()={torch.cuda.device_count()}"
    )
    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    worker = LocateAnythingRGBTWorker(
        args.model_path,
        device=device,
        generation_mode=args.generation_mode,
        question_prefix=args.question_prefix,
    )

    dataset = InferenceDataset(files_to_process)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_simple,
    )

    with open(output_jsonl, "a", encoding="utf-8") as outfile:
        progress_bar = tqdm(dataloader, desc=f"Chunk {args.chunk_index}", unit="batch")
        for batch_data in progress_bar:
            for item in batch_data:
                sample_id = item["id"]
                record = item["record"]
                visible_image_path = item["visible_image"]
                thermal_image_path = item["thermal_image"]
                expression = item["expression"]

                try:
                    visible_image = Image.open(visible_image_path).convert("RGB")
                    thermal_image = Image.open(thermal_image_path).convert("RGB")
                    output_text, question = worker.generate(
                        visible_image=visible_image,
                        thermal_image=thermal_image,
                        expression=expression,
                        max_new_tokens=args.max_new_tokens,
                    )
                    predictions = parse_prediction(output_text, visible_image.size[0], visible_image.size[1])
                    predictions = keep_only_first_box(predictions)
                    # GT 构造: 新版 RGB-T-REC 源为平铺的 record["bbox"] [x1,y1,x2,y2]
                    # + record["category_name"]; 兼容旧版嵌套 ground_truth.bbox (x_min...)
                    legacy_gt = record.get("ground_truth")
                    if isinstance(legacy_gt, dict) and "bbox" in legacy_gt:
                        gt_bbox = legacy_gt["bbox"]
                        gt_category = legacy_gt.get("lable", "target")
                        gt_box = [
                            float(gt_bbox["x_min"]),
                            float(gt_bbox["y_min"]),
                            float(gt_bbox["x_max"]),
                            float(gt_bbox["y_max"]),
                        ]
                    else:
                        b = record["bbox"]
                        gt_box = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                        gt_category = record.get("category_name", "target")

                    result_entry = {
                        "id": sample_id,
                        "image_id": item["image_id"],
                        "task_name": "referring_object_detection",
                        "expression": expression,
                        "predictions": predictions,
                        "ground_truth_objects": [{"name": gt_category, "bbox": gt_box}],
                        "categories": [gt_category],
                        "question": question,
                        "raw_output": output_text,
                        "visible_image_source_path": visible_image_path,
                        "thermal_image_source_path": thermal_image_path,
                        "annotation_source_path": args.annotation_file,
                        "target_bbox_id": record.get("target_bbox_id"),
                        "support_bbox_ids": record.get("support_bbox_ids", []),
                        "difficulty": record.get("difficulty"),
                        "task_category": record.get("task_category"),
                        "polarity": record.get("polarity"),
                        "task_budget": record.get("task_budget"),
                        "num_people": record.get("num_people"),
                        "ground_truth": record.get("ground_truth"),
                    }
                    outfile.write(json.dumps(result_entry, ensure_ascii=False) + "\n")
                    outfile.flush()
                except Exception as e:
                    print(f"Error on {sample_id}: {e}")
                    traceback.print_exc()
                    error_entry = {
                        "id": sample_id,
                        "image_id": item["image_id"],
                        "task_name": "referring_object_detection",
                        "expression": expression,
                        "error": str(e),
                        "visible_image_source_path": visible_image_path,
                        "thermal_image_source_path": thermal_image_path,
                        "annotation_source_path": args.annotation_file,
                    }
                    outfile.write(json.dumps(error_entry, ensure_ascii=False) + "\n")
                    outfile.flush()


if __name__ == "__main__":
    main()
