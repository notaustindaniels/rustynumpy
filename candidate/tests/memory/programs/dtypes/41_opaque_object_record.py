# The object flags on a fieldless void do not give its bytes an owner.
import pickle
import rustynumpy as np

for scalar in np.void, np.record:
    for source in np.dtype(object), np.dtype((object, (2,))):
        dtype = np.dtype((scalar, source))
        assert dtype.hasobject and dtype.names is None
        assert dtype.itemsize == source.itemsize and dtype.flags == source.flags
        for descriptor in dtype, pickle.loads(pickle.dumps(dtype)):
            assert descriptor.hasobject and descriptor.names is None
            data = np.zeros(3, descriptor)
            assert data.tobytes() == bytes(3 * dtype.itemsize)
            payload = b"X" * dtype.itemsize
            data[1] = payload
            assert data[1] == payload and data.copy().tobytes() == data.tobytes()
            try:
                data.view("u1")
            except TypeError:
                pass
            else:
                raise AssertionError("a view bypassed the object flags")
            del data

np.recarray((0,), dtype=object)
print("ok")
