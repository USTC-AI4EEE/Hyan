"""Run a one-step Hyan DE ensemble forecast from two NumPy input frames."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from model.hyan import Model

ROOT = Path(__file__).resolve().parent
NORMALIZATION = ROOT / "normalization"
# Each checkpoint keeps its evaluation seed even when the output order changes.
EVALUATION_SEED_INDEX = {"DE00": 3, "DE01": 1, "DE02": 2, "DE03": 0}
CHECKPOINTS = tuple(sorted(EVALUATION_SEED_INDEX))
GRID_SHAPE = (121, 240)
CHANNELS = 82
FORECAST_HOURS = 12


def _read_field(name: str, shape: tuple[int, ...]) -> np.ndarray:
    data = np.load(NORMALIZATION / f"{name}.npy", allow_pickle=False).astype(np.float32)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite values with shape {shape} in {name}.npy")
    return data


def read_normalization() -> tuple[np.ndarray, np.ndarray]:
    """Load the statistics in surface-first channel order."""

    def read_stat(stat: str) -> np.ndarray:
        surface = _read_field(f"surf_{stat}", (4,))
        pressure = _read_field(f"pres_{stat}", (6, 13))
        return np.concatenate((surface, pressure.ravel())).reshape(CHANNELS, 1, 1)

    mean = read_stat("mean")
    std = read_stat("std")
    if np.any(std <= 0):
        raise ValueError("Normalization requires positive standard deviations")
    return mean, std


def _utc_hour(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    timestamp = timestamp.astimezone(timezone.utc)
    if timestamp.minute or timestamp.second or timestamp.microsecond:
        raise ValueError("Initialization time must be on a whole UTC hour")
    return timestamp


@torch.inference_mode()
def predict(
    initial: np.ndarray, init_time: datetime, device: str | torch.device, seed: int
) -> np.ndarray:
    """Return the 12-hour forecasts in physical units, ordered by checkpoint ID."""
    init_time = _utc_hour(init_time)
    if seed < 0:
        raise ValueError("The seed must be nonnegative")
    expected = (2, CHANNELS, *GRID_SHAPE)
    if initial.shape != expected or initial.dtype.kind not in "fiu":
        raise ValueError(f"Expected two real-valued input frames with shape {expected}")
    initial = initial.astype(np.float32, copy=False)
    if not np.isfinite(initial).all():
        raise ValueError(f"Expected two finite input frames with shape {expected}")
    weight_paths = {name: ROOT / "weights" / f"{name}.bin" for name in CHECKPOINTS}
    missing = [path.name for path in weight_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints {', '.join(missing)}. See weights/README.md.")

    mean, std = read_normalization()
    normalized = (initial - mean) / std
    inputs = torch.from_numpy(normalized.reshape(1, 2 * CHANNELS, *GRID_SHAPE)).to(device)
    static = _read_field("static_fields", (2, *GRID_SHAPE))
    static_fields = torch.from_numpy(static[None]).to(device)
    model = Model(in_res=GRID_SHAPE).eval().to(device)

    valid = (init_time + timedelta(hours=FORECAST_HOURS)).strftime("%Y-%m-%dT%H:%M:%S")
    init_hour = int(init_time.timestamp() // 3600) % (2**64)
    members = []
    for name, weight_path in weight_paths.items():
        model.load_ckpt(weight_path)
        seed_parts = [seed, init_hour, EVALUATION_SEED_INDEX[name], 0]
        sample_seed = np.random.SeedSequence(seed_parts).generate_state(1)[0]
        torch.manual_seed(int(sample_seed))
        prediction = model.forecast(inputs, static_fields, (valid,), sample_ratio=1)
        normalized_forecast = prediction[0].cpu().numpy()
        members.append(normalized_forecast * std + mean)
    ensemble = np.stack(members)
    if not np.isfinite(ensemble).all():
        raise ValueError("The forecast contains non-finite values")
    return ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .npy with shape (2, 82, 121, 240)")
    parser.add_argument(
        "output",
        type=Path,
        help=f"Output .npy with shape (4, 82, 121, 240), ordered {', '.join(CHECKPOINTS)}",
    )
    parser.add_argument(
        "--init-time",
        type=datetime.fromisoformat,
        required=True,
        help="UTC timestamp of the latest input frame, e.g. 2020-01-01T00:00:00Z",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=20201201)
    args = parser.parse_args()
    if args.input.suffix != ".npy" or args.output.suffix != ".npy":
        parser.error("input and output paths must end in .npy")
    if not args.input.is_file():
        parser.error(f"Missing input file {args.input}")
    if args.output.exists() and args.input.samefile(args.output):
        parser.error("input and output must be different files")
    if not args.output.parent.is_dir() or args.output.is_dir():
        parser.error(f"Invalid output path {args.output}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    try:
        initial = np.load(args.input, allow_pickle=False)
        ensemble = predict(initial, args.init_time, device, args.seed)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    np.save(args.output, ensemble, allow_pickle=False)
    print(f"{args.output} {ensemble.shape} {ensemble.dtype} ({device}) [{', '.join(CHECKPOINTS)}]")


if __name__ == "__main__":
    main()
