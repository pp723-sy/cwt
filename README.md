# CWT-TSI

Model code for **"Public Transit Passenger Flow Forecasting Based on Multi-Node Continuous Wavelet Imaging"**.

CWT-TSI forecasts passenger flow at all stations of a public transit network for the next Q steps from the previous P steps (P = Q = 12 in the paper). It uses two representations of the same historical window:

1. **Wavelet image branch.** The station histories are concatenated in a fixed station order, standardized with one mean and standard deviation, and transformed with the real-valued Morlet wavelet (PyWavelets `morl`, scales 1-128). The log magnitudes are resized to a 128 x 128 single-channel image and normalized to [0, 1]. A ConvNeXt encoder (stages 3/3/9/3, widths 96/192/384/768, GroupNorm with one group) maps the image to an N x Q prediction.
2. **Time-series branch.** STBAN (spatiotemporal bottleneck attention, hidden size 128, 3 encoder and 3 decoder blocks, 3 reference points) processes the original node-time matrix and returns an N x Q prediction in passenger units.
3. **Fusion.** The two predictions are combined with two globally shared, softmax-normalized learnable weights.

## Files

| File | Content |
|---|---|
| `cwt_tsi/cwt_imaging.py` | Multi-node continuous wavelet imaging (`make_signal`, `scalogram_to_image`, `window_to_image`) |
| `cwt_tsi/model.py` | ConvNeXt image branch, STBAN time-series branch, and learnable fusion (`ConvNeXtSTBAN`) |
| `example.py` | Builds the image of a random window and runs a forward pass |
| `requirements.txt` | Python dependencies |

The options `halo_local_enabled` and `local_focus_enabled` are disabled by default and were not used in the paper.

## Usage

```bash
pip install -r requirements.txt
python example.py --num_nodes 44 --slots_per_day 216    # XMBRT-sized network, 5-min data
python example.py --num_nodes 276 --slots_per_day 108   # BJMetro-sized network, 10-min data
```

Model inputs for a batch of B windows with N stations:

| Argument | Shape | Meaning |
|---|---|---|
| `x_image` | (B, 1, 128, 128) | wavelet image from `window_to_image` |
| `x_ts` | (B, N, P) | history standardized with the training-set mean and standard deviation |
| `te` | (B, P + Q, 2) | (day index, within-day slot) of every historical and future step |
| `mean`, `std` | scalars | training-set statistics used to map STBAN outputs back to passenger units |

The output has shape (B, N, Q) in passenger units.



