# lexsort() allocates room for as many arrays as the sequence says it has. If there is no memory for that, the
# process ends ("memory allocation of ... bytes failed"), and with 2**62 there is a panic ("capacity overflow").
import rustynumpy as np

for count in (2**45, 2**62):
    try:
        np.lexsort(range(count))
    except (MemoryError, ValueError, OverflowError):
        pass
print("ok")
