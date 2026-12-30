# Hyan

Hyan is a 1.5° global deep-learning ensemble weather forecasting model built on a Transformer architecture with state-adaptive hidden perturbations. At each injection layer, a lightweight bottleneck network predicts mixing coefficients from local latent features, producing spatially varying perturbations conditioned on the atmospheric state. Each ensemble member is generated in a single forward pass per forecast step. This release includes the four checkpoints of Hyan DE, the deep-ensemble variant, used in the WeatherBench2 evaluation. [Paper (PDF)](https://arxiv.org/pdf/2612.05152)

<p align="center">
  <img src="assets/hyan-jet-15d.webp" width="480" alt="Four Hyan forecasts of the 250 hPa jet stream over 15 days. The 45 m/s contours for DE00 (cyan), DE01 (orange), DE02 (pink) and DE03 (green) start close together and gradually diverge.">
</p>

## Run the example

The example script runs one 12-hour step per checkpoint and saves all four forecasts in a single NumPy array.

Download `Hyan-weights.zip` into the `Hyan/` directory. Extracting it from there puts the four checkpoints in `weights/` and the two-frame ERA5 example in `examples/`. [Download and verification instructions](weights/README.md)

Run these commands from `Hyan/` with Python 3.11.

```bash
unzip Hyan-weights.zip
python -m pip install -r requirements.txt
python forecast.py examples/era5_20200101_00.npy forecast.npy \
  --init-time 2020-01-01T00:00:00Z
```

The example initializes at 2020-01-01 00 UTC and predicts 2020-01-01 12 UTC. The script uses CUDA when available. Use `--device cpu` to run on CPU.

For a particular CPU or CUDA build of PyTorch, install matching `torch` and `torchvision` builds before installing the requirements. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

## NumPy format

| Array | Shape | Meaning |
|---|---|---|
| Input | `(2, 82, 121, 240)` | Float32 physical values at `t−12h` and `t`, oldest frame first |
| Output | `(4, 82, 121, 240)` | Float32 physical values at `t+12h`, ordered `DE00, DE01, DE02, DE03` |

In the output array, the first axis follows the checkpoint number; for example, `forecast[0]` comes from `DE00.bin`. Each checkpoint has a fixed random stream for a given initialization time and `--seed` (default `20201201`). Times without a UTC offset are interpreted as UTC.

The grid is 1.5° with latitude from 90°N to 90°S and longitude from 0° to 358.5°E. Both arrays use the channel order below.

| Zero-based channels | Variable | Units |
|---|---|---|
| 0 | 2 m temperature | K |
| 1 | 10 m U wind | m/s |
| 2 | 10 m V wind | m/s |
| 3 | Mean sea-level pressure | Pa |
| 4–16 | Geopotential | m²/s² |
| 17–29 | Specific humidity | kg/kg |
| 30–42 | U wind | m/s |
| 43–55 | V wind | m/s |
| 56–68 | Temperature | K |
| 69–81 | Vertical velocity | Pa/s |

The pressure-level order in hPa is `1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50`. The script normalizes the two dynamic frames with the supplied surface and pressure statistics and converts the prediction back to physical units. The bundled static fields are the land–sea mask and surface geopotential, passed directly to the model.

## Repository files

- `forecast.py` runs one forward call per checkpoint at the same lead time.
- `model/hyan.py` defines the Hyan encoder, processor and decoder.
- `model/weather_swin.py` contains the shared attention blocks and the adaptive noise-injection module.
- `normalization/` contains the surface and pressure-level means and standard deviations, together with the two static fields.
- `weights/` contains download instructions and SHA-256 checksums. Extracting the archive adds the four checkpoints `DE00.bin` through `DE03.bin` to this folder.
- `examples/` is created by extracting the archive and contains the example input `era5_20200101_00.npy`.

The model includes the pure-PyTorch inverse spherical harmonic transform from torch-harmonics 0.8.1 (BSD-3-Clause), used to generate the spherical noise. [Third-party license](model/_torch_harmonics/LICENSE) · [torch-harmonics](https://github.com/NVIDIA/torch-harmonics)

## Data attribution

The example and static fields were extracted from the conservatively regridded WeatherBench2 ERA5 archive.
