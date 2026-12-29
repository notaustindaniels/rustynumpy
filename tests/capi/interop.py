"""Exercise the three unmodified packages together, in every import order.

Run with a reference NumPy wheel installed. Supply either the parent
directory of a port built as numpy or a separate Python interpreter
using the port as its only NumPy. Alternatively pass --reference and --port
with a coordinator environment in which no NumPy is installed.
"""

import argparse
import hashlib
import importlib
import importlib.util
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGES = ("scipy", "pandas", "matplotlib")


def reflected(i, n):
    if i < 0:
        return -i - 1
    if i >= n:
        return 2 * n - i - 1
    return i


def filters(np, scipy_signal):
    # All filters fit the image, including a seven-tap filter on seven
    # columns. The reference uses Python arithmetic and defined indices.
    taps = [1, 2, 4, 2, 1, 3, 2]
    checks = []
    for dtype, output in (
        (np.uint8, np.float32),
        (int, np.float64),
        (np.float32, np.float32),
        (float, float),
        (np.complex64, np.complex64),
        (complex, complex),
    ):
        src = np.arange(13 * 24).reshape(13, 24) % 11
        if dtype in (np.complex64, complex):
            src = src + 1j * src[:, ::-1]
        src = src.astype(dtype)
        kernel = np.asarray(taps, dtype=dtype)
        for image in (src[:, 1::2], src[::-1, 1::2].T, src[1:8, 1:15:2]):
            rows = image.tolist()
            height, width = image.shape
            result = scipy_signal.sepfir2d(image, kernel, kernel[::3])
            expected = [
                [
                    sum(
                        rows[reflected(i - a, height)][reflected(j - b, width)] * v * u
                        for a, v in enumerate(taps[::3], -1)
                        for b, u in enumerate(taps, -3)
                    )
                    for j in range(width)
                ]
                for i in range(height)
            ]
            assert result.dtype == output
            np.testing.assert_array_equal(result, expected)
            assert image.tolist() == rows
            checks.append(result.tobytes())
    return checks


def exercise(order, mode, directory):
    watched = [signal.SIGINT]
    if hasattr(signal, "SIGUSR1"):
        watched.append(signal.SIGUSR1)
    before = [signal.getsignal(s) for s in watched]
    assert "numpy" not in sys.modules
    for name in order:
        importlib.import_module(name)
    import matplotlib
    import numpy as np
    import pandas as pd
    import scipy
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from scipy import fft
    from scipy import signal as scipy_signal

    assert hasattr(np, "__rustynumpy_version__") == (mode == "port")
    assert np.__version__ == "2.5.3"
    if "PYTHONPATH" in os.environ:
        expected_root = Path(os.environ["PYTHONPATH"]) / "numpy"
        assert Path(np.__file__).resolve().parent == expected_root.resolve()
    if mode == "port":
        native = sys.modules["numpy._rust"]
        assert (
            Path(native.__file__).resolve().parent == Path(np.__file__).resolve().parent
        )
    assert before == [signal.getsignal(s) for s in watched]
    sample = [0, 1, 2, 3, 4, 3, 2, 1, 0, -1, -2, -3, -4, -3, -2, -1] * 4
    expected = np.array(sample, dtype=np.float64)
    original = pd.Series(expected.copy(), name="signal")
    original.iloc[2::8] = np.nan
    # pandas calls SciPy's shape-preserving cubic interpolator. The
    # missing samples are on linear sections with known exact values.
    filled = original.interpolate(method="pchip")
    np.testing.assert_array_equal(filled.to_numpy(), expected)
    assert original.isna().sum() == 8
    wave = filled.to_numpy()
    spectrum = fft.rfft(wave)
    amplitude = np.abs(spectrum) / (len(wave) / 2)
    assert spectrum[0] == 0 and amplitude.argmax() == 4
    assert filled.groupby(filled.index // 16).sum().tolist() == [0.0] * 4
    fig = Figure(figsize=(8, 3.2), dpi=125, facecolor="#f9faf8")
    canvas = FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": (1.7, 1)})
    fig.subplots_adjust(left=0.065, right=0.97, top=0.82, bottom=0.19, wspace=0.33)
    axes = (
        (left, "Interpolated samples", "Sample"),
        (right, "Fourier amplitudes", "Frequency bin"),
    )
    for ax, title, xlabel in axes:
        ax.set_facecolor(fig.get_facecolor())
        ax.set_title(
            title, loc="left", pad=12, fontsize=12, weight="bold", color="#163533"
        )
        ax.set_xlabel(xlabel, color="#385350", fontsize=9)
        ax.tick_params(labelsize=8, colors="#385350")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d7e1de", lw=0.65)
        ax.set_axisbelow(True)
    filled.plot(ax=left, lw=1.8, color="#067068")
    left.scatter(filled.index[2::8], wave[2::8], s=24, c="#ba532e", zorder=3)
    right.bar(np.arange(len(amplitude)), amplitude, width=0.95, color="#067068")
    pixels, size = canvas.print_to_buffer()
    assert size == (1000, 400) and len(pixels) == 4 * size[0] * size[1]
    canvas.print_png(directory / "figure.png")
    assert before == [signal.getsignal(s) for s in watched]
    results = filters(np, scipy_signal)
    (directory / "arrays.bin").write_bytes(
        wave.tobytes() + spectrum.tobytes() + b"".join(results)
    )
    (directory / "rgba.bin").write_bytes(pixels)
    info = {
        "packages": {m.__name__: m.__version__ for m in (np, scipy, pd, matplotlib)},
        "canvas": size,
        "filter_checks": len(results),
        "samples": len(sample),
        "interpolated": 8,
        "peak_bin": int(amplitude.argmax()),
    }
    (directory / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--port", type=Path)
    group.add_argument("--port-python", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to enable the assertions")
    if args.port and not (args.port / "numpy" / "__init__.py").is_file():
        parser.error("--port must contain the generated numpy package")
    if args.reference:
        if not args.port or not (args.reference / "numpy" / "__init__.py").is_file():
            parser.error("--reference needs a separate NumPy wheel tree and --port")
        if importlib.util.find_spec("numpy") is not None:
            parser.error("--reference requires an environment without NumPy")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    baseline = None
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for index, order in enumerate(itertools.permutations(PACKAGES)):
            for mode in ("reference", "port"):
                dest = work / f"{index}-{mode}"
                dest.mkdir()
                env = dict(os.environ)
                for variable in ("PYTHONHOME", "PYTHONPATH", "PYTHONOPTIMIZE"):
                    env.pop(variable, None)
                env.update(
                    MPLBACKEND="Agg",
                    PYTHONNOUSERSITE="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    VECLIB_MAXIMUM_THREADS="1",
                    MPLCONFIGDIR=str(dest / "config"),
                    XDG_CACHE_HOME=str(dest / "cache"),
                    HOME=str(dest),
                )
                exe = sys.executable
                flag = "-I"
                root = args.port if mode == "port" else args.reference
                if root:
                    env["PYTHONPATH"] = str(root.resolve())
                    flag = "-P"
                elif mode == "port":
                    exe = str(args.port_python.absolute())
                command = [
                    exe,
                    flag,
                    Path(__file__).resolve(),
                    "_exercise",
                    mode,
                    *order,
                ]
                subprocess.run(command, cwd=dest, env=env, check=True)
                files = {
                    f: (dest / f).read_bytes()
                    for f in ("arrays.bin", "rgba.bin", "figure.png", "metrics.json")
                }
                if baseline is None:
                    baseline = files
                    if args.output:
                        (args.output / "figure.png").write_bytes(files["figure.png"])
                diffs = [k for k in baseline if baseline[k] != files[k]]
                key = "/".join((mode, *order))
                report[key] = {
                    "sha256": {
                        k: hashlib.sha256(b).hexdigest() for k, b in files.items()
                    },
                    "changed": diffs,
                    **json.loads(files["metrics.json"]),
                }
                if args.output:
                    (args.output / "comparison.json").write_text(
                        json.dumps(report, indent=2) + "\n"
                    )
                print(key, diffs or "identical", flush=True)
    if any(x["changed"] for x in report.values()):
        raise SystemExit("Different results across runs")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_exercise"]:
        exercise(sys.argv[3:], sys.argv[2], Path.cwd())
    else:
        main()
