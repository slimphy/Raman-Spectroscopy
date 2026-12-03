"""실측형 비균일 취득축 -> production 균일격자 전처리를 포함한 PeakNet 재학습.

기본은 검증된 s7에서 낮은 학습률로 이어 학습한다. ``--from-scratch``를 주면 무작위
초기화로 시작한다. production 체크포인트는 자동 교체하지 않는다.
"""
from __future__ import annotations

import argparse
import os

import torch

import ml_predictor as ML


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="peaknet_s9_grid.pth")
    p.add_argument("--init", default="peaknet_s7.pth")
    p.add_argument("--from-scratch", action="store_true")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grid-aug", type=float, default=0.80)
    p.add_argument("--point-count-aug", action="store_true",
                   help="also vary point count; default keeps the actual 4096-point acquisition")
    p.add_argument("--seed", type=int, default=20260813)
    p.add_argument("--hall-max", type=float, default=0.25)
    args = p.parse_args()
    if not 0.0 <= args.grid_aug <= 1.0:
        p.error("--grid-aug must be between 0 and 1")
    init = None if args.from_scratch else args.init
    if init is not None and not os.path.exists(init):
        p.error(f"initial checkpoint not found: {init}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ML.train(epochs=args.epochs, steps=args.steps, bs=args.batch, lr=args.lr,
             device=dev, ckpt=args.out, seed=args.seed, ema_decay=0.995,
             grid_aug_prob=args.grid_aug, grid_point_count_aug=args.point_count_aug,
             init_ckpt=init, hall_max=args.hall_max)


if __name__ == "__main__":
    main()
