# An explicit byte count on a block of zero elements is metadata. Expanding
# the block into array axes leaves no bytes for those elements. Files can
# still contain padding that must be consumed, including a partial record.
import tempfile

import rustynumpy as np

empty = np.dtype(("i4", (0,)))
for itemsize in (1, 64, 8193):
    block = np.dtype((empty, itemsize))
    assert block.itemsize == itemsize and block.subdtype == empty.subdtype
    with tempfile.TemporaryFile() as stream:
        length = itemsize * 3 - 1
        stream.write(b"x" * length)
        stream.seek(0)
        a = np.fromfile(stream, block, 4)
        assert a.shape == (2, 0) and a.nbytes == 0
        assert stream.tell() == length
        stream.seek(0)
        a = np.fromfile(stream, block)
        assert a.shape == (2, 0) and a.nbytes == 0
        assert stream.tell() == itemsize * 2
    for make in (
        lambda block: np.fromiter([1, 2], block),
        lambda block: np.arange(2).astype(block, order="F"),
        lambda block: np.array(5, dtype=block),
        lambda block: np.nditer([np.arange(2), None], op_dtypes=[None, block]),
        lambda block: np.dtype((block, (2,))),
        lambda block: np.dtype([("nested", block)]),
    ):
        try:
            make(block)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("padded block was materialized")
print("ok")
