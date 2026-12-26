# Uses freed memory. The assignment warns that the imaginary parts are lost, after it has taken the
# addresses of both arrays, and `warnings.showwarning` shrinks one of them.
import warnings
import rustynumpy as np

box = [np.zeros(1000)]


def show(*args):
    if box:
        try:
            box.pop().resize(0)
        except (ValueError, BufferError):
            pass  # The array is in use.


warnings.simplefilter("always")
warnings.showwarning = show
box[0][...] = np.ones(1000, complex)
print("ok")
