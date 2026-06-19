#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from nemo.collections.asr.models import ClusteringDiarizer
from omegaconf import OmegaConf


DEFAULT_CONFIG = Path(os.environ.get("ZXF_DIAR_CONFIG", str(Path(__file__).resolve().parents[1] / "conf" / "diar_infer_meeting.upstream.yaml")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeMo ClusteringDiarizer with official meeting YAML.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-num-speakers", type=int, default=8)
    parser.add_argument("--device", default=None, help="Example: cuda:0 or cpu. Default follows NeMo config.")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.diarizer.manifest_filepath = str(args.manifest)
    cfg.diarizer.out_dir = str(args.out_dir)
    cfg.diarizer.clustering.parameters.max_num_speakers = args.max_num_speakers
    if args.device:
        cfg.device = args.device
    args.out_dir.mkdir(parents=True, exist_ok=True)

    diarizer = ClusteringDiarizer(cfg=cfg)
    diarizer.diarize()
    print(f"wrote NeMo clustering outputs under {args.out_dir}")


if __name__ == "__main__":
    main()
