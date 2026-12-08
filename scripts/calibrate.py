"""Compute and plot calibration curves for HazeMatching inference results.

Usage:
    uv run python scripts/calibrate.py zebrafish --results-dir data/zebrafish
    uv run python scripts/calibrate.py microtubule --results-dir data/microtubule --output calibration.pdf
"""

from pathlib import Path
from typing import Annotated, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import typer
from tifffile import imread, TiffFile
from tqdm import tqdm

from hazematching.calibration import Calibration, plot_calibration
from hazematching.datasets import canonical_subset, format_subset_options
from hazematching.datasets.data_norm import normalize

app = typer.Typer()

RESULT_FOLDER_TEMPLATES = ("{folder}_results", "{folder}_result_samples")


def _resolve_results_path(results_dir: Path, folder: str, subset: str) -> Path:
    """Find split results directly or inside the subset's extracted paper archive."""
    roots = (results_dir, results_dir / f"{subset}_test_val_result_samples")
    candidates = [
        root / template.format(folder=folder)
        for root in roots
        for template in RESULT_FOLDER_TEMPLATES
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    tried = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"No results folder for '{folder}' in {results_dir} (tried: {tried})")


def _load_samples(result_file: Path, n_samples: int) -> np.ndarray:
    """Load a result TIFF and reduce it to (n_samples, H, W).

    Supports infer.py output (samples, steps, H, W) -> last ODE step,
    and paper result stacks (samples, 1, 1, H, W).
    """
    with TiffFile(result_file) as tif:
        image = tif.asarray().astype("float32")

    if image.ndim == 5 and image.shape[1:3] == (1, 1):
        samples = image[:, 0, 0]
    elif image.ndim == 4:
        samples = image[:, 0] if image.shape[1] == 1 else image[:, -1]
    elif image.ndim == 3:
        samples = image
    else:
        raise ValueError(f"Unexpected result shape {image.shape} in {result_file}")

    if samples.shape[0] < n_samples:
        raise ValueError(
            f"{result_file} has {samples.shape[0]} samples, but n_samples={n_samples} was requested."
        )
    return samples[:n_samples]


def _load_split(
    results_dir: Path,
    data_dir: Path,
    subset: str,
    folder: str,
    n_samples: int,
    device: torch.device,
):
    """Load predictions and confocal targets for one split (val or test).

    Returns pred (N, H, W, 1), std (N, H, W, 1), target (N, H, W, 1).
    """
    results_path = _resolve_results_path(results_dir, folder, subset)
    data_path = data_dir / folder

    image_files = sorted(f for f in results_path.iterdir() if f.suffix == ".tif")

    pred_list, std_list, target_list = [], [], []
    for result_file in tqdm(image_files, desc=folder, leave=False):
        samples = _load_samples(result_file, n_samples)  # (n_samples, H, W)

        raw_path = data_path / result_file.name
        if subset != "neuron":
            samples = normalize(samples, subset, channel=0, path=raw_path)

        # Confocal target: channel 0 of the original tif, in normalized space.
        raw = imread(raw_path).astype("float32")
        target_image = normalize(raw[0:1], subset, channel=0, path=raw_path).squeeze(0)
        
        # Microtubule predictions are center-cropped in infer.py; crop GT to match
        if subset == "microtubule":
            h, w = target_image.shape
            ph, pw = samples.shape[-2:]
            top, left = (h - ph) // 2, (w - pw) // 2
            target_image = target_image[top : top + ph, left : left + pw]

        if target_image.shape != samples.shape[-2:]:
            raise ValueError(
                f"Shape mismatch for {result_file.name}: prediction "
                f"{samples.shape[-2:]}, target {target_image.shape}"
            )
        mmse = np.mean(samples, axis=0, keepdims=True)  # (1, H, W)

        samples_t = torch.tensor(samples, device=device)
        std = torch.std(samples_t, dim=0, keepdim=True).cpu().numpy()  # (1, H, W)

        pred_list.append(mmse)
        std_list.append(std)
        target_list.append(target_image[np.newaxis])  # (1, H, W)

    # Stack and add channel dim for Calibration (expects shape N, H, W, C)
    pred = np.concatenate(pred_list, axis=0)[..., np.newaxis]
    std = np.concatenate(std_list, axis=0)[..., np.newaxis]
    target = np.concatenate(target_list, axis=0)[..., np.newaxis]
    return pred, std, target


@app.command()
def calibrate(
    subset: Annotated[
        str, typer.Argument(help=f"Dataset subset. One of: {format_subset_options()}")
    ],
    results_dir: Annotated[
        Path,
        typer.Option(
            help="Directory containing val_results/ and test_results/ (from infer.py), or val_result_samples/ and test_result_samples/ (paper archive), directly or inside <subset>_test_val_result_samples/."
        ),
    ],
    data_dir: Annotated[
        Path, typer.Option(help="Root data directory containing subset folders.")
    ] = Path("data"),
    output: Annotated[
        Optional[Path],
        typer.Option(
            help="Path for the output PDF. Defaults to <results_dir>/calibration.pdf."
        ),
    ] = None,
    n_samples: Annotated[
        int, typer.Option(help="Number of posterior samples to use for MMSE/std.")
    ] = 50,
    num_bins: Annotated[
        int, typer.Option(help="Number of bins for calibration stats.")
    ] = 50,
):
    try:
        subset = canonical_subset(subset)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)

    if output is None:
        output = results_dir / "calibration.pdf"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subset_dir = data_dir / subset

    typer.echo("Loading val split...")
    pred_val, std_val, target_val = _load_split(
        results_dir, subset_dir, subset, "val", n_samples, device
    )

    typer.echo("Loading test split...")
    pred_test, std_test, target_test = _load_split(
        results_dir, subset_dir, subset, "test", n_samples, device
    )

    # Fit calibration factors on val
    typer.echo("Fitting calibration on val...", nl=False)
    calib = Calibration(num_bins=num_bins)
    _, factors = calib.get_calibrated_factor_for_stdev(pred_val, std_val, target_val)
    typer.echo(" done")

    scalar = factors["scalar"].item()
    offset = factors["offset"].item()
    typer.echo(f"Calibration factors: Scaling factor (α) = {scalar:.4f}, Offset (β) = {offset:.4f}")

    scaled_std_test = np.clip(
        std_test * factors["scalar"] + factors["offset"], a_min=0, a_max=None
    )

    typer.echo("Computing test stats...", nl=False)
    calib_test = Calibration(num_bins=num_bins)
    stats_test = calib_test.compute_stats(pred_test, scaled_std_test, target_test)
    stats_test_unscaled = Calibration(num_bins=num_bins).compute_stats(
        pred_test, std_test, target_test
    )
    typer.echo(" done")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.set_title(f"{subset.upper()} Calibration", fontsize=18, fontweight="bold")
    plot_calibration(
        ax,
        "HazeMatching (scaled)",
        stats_test,
        show_identity=True,
        scaling_factor=scalar,
        offset=offset,
    )
    plot_calibration(ax, "HazeMatching (unscaled)", stats_test_unscaled)

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"Saved calibration plot to {output}")


if __name__ == "__main__":
    app()
