"""Minimal example: build the wavelet image of one window and run CWT-TSI on it.

Random numbers stand in for passenger flow; the example only checks shapes and
reports the parameter count for a given network size.
"""
import argparse

import numpy as np
import torch

from cwt_tsi import ConvNeXtSTBAN, window_to_image

parser = argparse.ArgumentParser()
parser.add_argument("--num_nodes", type=int, default=44)          # XMBRT 44, HZMetro 80, BJMetro 276
parser.add_argument("--slots_per_day", type=int, default=216)     # 216 for 5-min data, 108 for 10-min data
parser.add_argument("--history", type=int, default=12)
parser.add_argument("--horizon", type=int, default=12)
args = parser.parse_args()

rng = np.random.default_rng(0)
batch = 2
windows = rng.poisson(30, size=(batch, args.num_nodes, args.history)).astype(np.float32)

# image branch input: one single-channel 128x128 wavelet image per window
x_image = torch.stack([window_to_image(w) for w in windows])                 # (B, 1, 128, 128)

# time-series branch input, standardized with training-set statistics (here: the batch)
mean, std = float(windows.mean()), float(windows.std())
x_ts = torch.from_numpy((windows - mean) / std)                              # (B, N, P)

# temporal indices for the P historical and Q future steps: (day block, within-day slot)
steps = np.arange(args.history + args.horizon)
te = torch.from_numpy(np.stack([steps // args.slots_per_day, steps % args.slots_per_day], -1))
te = te.unsqueeze(0).repeat(batch, 1, 1)                                     # (B, P+Q, 2)

model = ConvNeXtSTBAN(num_nodes=args.num_nodes, predict_length=args.horizon, history_step=args.history,
                      image_channels=1, time_slots_per_day=args.slots_per_day)
model.eval()
with torch.no_grad():
    pred = model(x_image, x_ts, te, mean, std)                               # (B, N, Q), passenger units

print("prediction shape:", tuple(pred.shape))
print("parameters:", sum(p.numel() for p in model.parameters()))
print("fusion weights (image, STBAN):", torch.softmax(model.weight, 0).tolist())
