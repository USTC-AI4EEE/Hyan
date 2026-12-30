# Hyan DE checkpoints and ERA5 example

Download `Hyan-weights.zip` into the `Hyan/` repository root. [Google Drive](https://drive.google.com/file/d/1ro2yRra0gGQYnub7srZGk2-D_K3locCC/view?usp=drive_link)

<!-- Replace GOOGLE_DRIVE_WEIGHTS_URL with the public download link. -->

The archive keeps the checkpoints and the example in two separate folders. Extract it from `Hyan/` so that both folders sit at the repository root, then verify all five files.

```bash
unzip Hyan-weights.zip
(cd weights && sha256sum -c SHA256SUMS)
```

After extraction, the two folders are separate:

```text
Hyan/
├── weights/
│   ├── DE00.bin
│   ├── DE01.bin
│   ├── DE02.bin
│   └── DE03.bin
└── examples/
    └── era5_20200101_00.npy
```

The four checkpoints go in `weights/`. The example input goes in `examples/era5_20200101_00.npy` and contains ERA5 fields for 2019-12-31 12 UTC and 2020-01-01 00 UTC. Do not move the checkpoints and the example into the same folder: `forecast.py` reads the checkpoints from `weights/` and the example from `examples/`. [Run the example](../README.md#run-the-example)
