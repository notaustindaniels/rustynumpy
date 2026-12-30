"""Exercise the compiled PyPI wheels without recompiling any of them.

Run once with the NumPy 2.5.3 wheel, then again with PYTHONPATH pointing at
the generated parent directory of the port and the argument --port.
"""

import io
import sys
from importlib.machinery import EXTENSION_SUFFIXES

import numpy as np


def check_filter(signal):
    # The filter fits on each axis. Check a transposed input and a
    # non-contiguous kernel against an independent symmetric extension.
    image = np.arange(198.0).reshape(11, 18)[:, ::2].T
    taps = np.array([0.25, 7.0, 0.5, 7.0, 0.25])[::2]
    result = signal.sepfir2d(image, taps, taps)
    n, m = image.shape
    expected = [
        [
            sum(
                image[min(n - 1, max(0, i + di)), min(m - 1, max(0, j + dj))] * u * v
                for di, u in enumerate(taps, start=-1)
                for dj, v in enumerate(taps, start=-1)
            )
            for j in range(m)
        ]
        for i in range(n)
    ]
    np.testing.assert_array_equal(result, expected)


def main(port):
    assert np.__version__ == "2.5.3"
    assert hasattr(np, "__rustynumpy_version__") == port, np.__file__
    import scipy
    from scipy import fft, linalg, ndimage, signal, sparse, special

    matrix = np.array([[2.0, -1.0], [-1.0, 2.0]])
    np.testing.assert_allclose(linalg.inv(matrix) @ matrix, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(linalg.eigh(matrix)[0], [1, 3])
    np.testing.assert_allclose(special.erf([0.0, 1.0]), [0.0, 0.842700792949715])
    np.testing.assert_allclose(special.gamma(2.5), 1.329340388179137)
    np.testing.assert_allclose(special.expit(matrix), 1 / (1 + np.exp(-matrix)))
    np.testing.assert_allclose(fft.rfft(matrix), [[1, 3], [1, -3]])
    np.testing.assert_array_equal(ndimage.median_filter([1, 4, 2], 3), [1, 2, 2])
    indices = ndimage.distance_transform_bf(
        [0, 1, 1], return_distances=False, return_indices=True
    )
    np.testing.assert_array_equal(indices, [[0, 0, 0]])
    check_filter(signal)
    from scipy.stats import sampling

    assert sampling.TransformedDensityRejection
    compressed = sparse.csr_array(matrix)
    np.testing.assert_array_equal(compressed @ [1.0, 2.0], [0.0, 3.0])
    print(
        "SciPy",
        scipy.__version__,
        "linalg, special, fft, ndimage, signal and sparse passed",
        flush=True,
    )

    import pandas as pd

    frame = pd.DataFrame(
        {"group": ["a", "b", "a", None], "value": [1.0, 2.0, 3.0, np.nan]}
    )
    assert frame.groupby("group").sum().value.tolist() == [4.0, 2.0]
    cats = pd.CategoricalIndex(["a", "b"], categories=["a", "b"])
    assert cats.codes.tolist() == [0, 1]
    dates = pd.date_range("2024-02-28", periods=3)
    assert dates.day.tolist() == [28, 29, 1]
    from pandas._libs._ujson import ujson_dumps

    stamp = np.datetime64("2020-01-01T00:00:00", "s")
    assert ujson_dumps([stamp], iso_dates=True) == '["2020-01-01T00:00:00.000"]'
    print("pandas", pd.__version__, "grouping, dates and JSON passed", flush=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2)
    axes[0, 0].plot(np.arange(3), [3, 1, 2])
    axes[0, 1].scatter([1, 2], [2, 3], c=[2, 3])
    axes[1, 0].imshow(matrix)
    axes[1, 1].contourf(matrix)
    fig.canvas.draw()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    assert buf.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
    plt.close(fig)
    print("matplotlib", matplotlib.__version__, "Agg canvas and PNG passed")

    if port:
        native = {
            mod.__file__
            for name, mod in sys.modules.copy().items()
            if name.startswith("numpy.")
            and str(getattr(mod, "__file__", "")).endswith(tuple(EXTENSION_SUFFIXES))
        }
        assert native == {sys.modules["numpy._rust"].__file__}, native


if __name__ == "__main__":
    main(sys.argv[1:] == ["--port"])
