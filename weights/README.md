# Hyan DE checkpoints and ERA5 example

Download `Hyan-weights.zip` (1.63 GB) into the `Hyan/` repository root. [Google Drive](https://drive.google.com/file/d/1ro2yRra0gGQYnub7srZGk2-D_K3locCC/view?usp=drive_link)

<!-- Replace GOOGLE_DRIVE_WEIGHTS_URL with the public download link. -->

Extract the archive from `Hyan/` and verify all five files.

```bash
unzip Hyan-weights.zip
(cd weights && sha256sum -c SHA256SUMS)
```

The four checkpoints go in `weights/`. The example input goes in `examples/era5_20200101_00.npy` and contains ERA5 fields for 2019-12-31 12 UTC and 2020-01-01 00 UTC. [Run the example](../README.md#run-the-example)
