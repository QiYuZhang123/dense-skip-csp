"""Evaluate a saved baseline or DS-CSP checkpoint on an ImageFolder split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from aligned_models import build_model as build_econvnext
from csp_dense_models import build_model as build_cspresnet


def construct(ckpt: dict, host: str):
    config = ckpt["args"]
    model_name = config["model"]
    if host == "econvnext":
        kwargs = {"num_classes": 100}
        if config.get("depth_boost"):
            stage, extra = config["depth_boost"]
            kwargs["depth_boost"] = {stage: extra}
        if config.get("skip_end_fusion"):
            kwargs["skip_end_fusion"] = True
        if config.get("global_end_fusion_stages"):
            kwargs["global_end_fusion_stages"] = tuple(config["global_end_fusion_stages"])
        if model_name == "denseskipcsp":
            kwargs["skip_ratio"] = config.get("skip_ratio", 0.25)
            kwargs["active_stages"] = tuple(config.get("active_stages", (2, 3)))
        model = build_econvnext(model_name, **kwargs)
    else:
        model = build_cspresnet(model_name, num_classes=100)
    model.load_state_dict(ckpt["model"], strict=True)
    return model, model_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", choices=("econvnext", "cspresnet"), required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="ImageFolder split root, e.g. DATA/eval_final")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--gates-off", action="store_true")
    parser.add_argument("--stage-off", type=int, choices=(2, 3),
                        help="zero gates in one enhanced stage (zero-based index)")
    parser.add_argument("--gate-off", nargs=2, type=int, metavar=("STAGE", "BLOCK"),
                        help="zero one gate; both indices are zero-based")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, help="also write the JSON result to this file")
    args = parser.parse_args()
    if sum((args.gates_off, args.stage_off is not None, args.gate_off is not None)) > 1:
        parser.error("choose at most one gate intervention")
    if args.precision == "fp16" and not args.device.startswith("cuda"):
        parser.error("FP16 evaluation requires CUDA")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, model_name = construct(checkpoint, args.host)
    if args.gates_off or args.stage_off is not None or args.gate_off is not None:
        with torch.no_grad():
            if args.host == "econvnext":
                stages = ((2, 3) if args.gates_off else
                          (args.stage_off,) if args.stage_off is not None else
                          (args.gate_off[0],))
                for stage_index in stages:
                    fusions = model.stages[stage_index].spatial_fusions
                    if fusions is None:
                        parser.error(f"stage {stage_index} has no DS-CSP gates")
                    indices = (range(len(fusions)) if args.gate_off is None else
                               (args.gate_off[1],))
                    for block_index in indices:
                        if not 0 <= block_index < len(fusions):
                            parser.error(f"block index out of range: {block_index}")
                        fusions[block_index].beta_raw.zero_()
            else:
                stages = ((2, 3) if args.gates_off else
                          (args.stage_off,) if args.stage_off is not None else
                          (args.gate_off[0],))
                for stage_index in stages:
                    beta = getattr(model.stages[stage_index], "beta_raw", None)
                    if beta is None:
                        parser.error(f"stage {stage_index} has no DS-CSP gates")
                    if args.gate_off is None:
                        beta.zero_()
                    else:
                        block_index = args.gate_off[1]
                        if not 0 <= block_index < len(beta):
                            parser.error(f"block index out of range: {block_index}")
                        beta[block_index].zero_()
    device = torch.device(args.device)
    model.to(device).eval()
    normalize = transforms.Normalize((.485, .456, .406), (.229, .224, .225))
    transform = transforms.Compose((
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), normalize,
    ))
    dataset = datasets.ImageFolder(args.data, transform)
    if len(dataset.classes) != 100:
        parser.error(f"expected 100 classes, found {len(dataset.classes)}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, drop_last=False,
                        pin_memory=device.type == "cuda")
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=args.precision == "fp16"):
                outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
    result = {"host": args.host, "model": model_name,
              "gates_off": args.gates_off, "stage_off": args.stage_off,
              "gate_off": args.gate_off, "precision": args.precision,
              "batch_size": args.batch_size, "correct": correct,
              "total": total, "top1_percent": 100 * correct / total}
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
