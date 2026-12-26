# Writes to freed memory. No element runs Python code here, but the handler of `np.errstate` does: it is
# called for the overflow of the first number, and shrinks the array that is being filled.
import rustynumpy as np

box = [np.zeros(1000, "f4")]


def handler(kind, flag):
    if box:
        try:
            box.pop().resize(0)
        except (ValueError, BufferError):
            pass  # The array is in use.


with np.errstate(over="call", call=handler):
    box[0][...] = [1e300] * 1000
print("ok")
