# An iterator goes on using memory that its operand has given back, with the DEFAULT
# reference check of `resize`: the operand has two references, one of the iterator and one
# on the stack.
import rustynumpy as np

it = np.nditer([np.arange(1000.0)])
try:
    it.operands[0].resize(100000)
except (ValueError, BufferError):
    pass  # refusing is right
total = sum(float(x) for x in it)
assert total == 499500.0, total
print("ok")
