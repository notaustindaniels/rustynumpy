# WRITES 7992 bytes to released memory. The output overlaps the input, so the ufunc works
# on a copy and copies the result back at the end. Before that it calls the handler of
# `np.errstate`, which moves the memory of the output.
import rustynumpy as np

a = np.ones(1000)


def handler(kind, flag):
    try:
        a.resize(1000000, refcheck=False)
    except (ValueError, BufferError):
        pass  # refusing is right


with np.errstate(all="call", call=handler):
    np.divide(a[:-1], 0, out=a[1:])
assert a[0] == 1 and a[1] in (1, np.inf), a
print("ok")
