# Abort: `Vec::with_capacity` and `vec!` of Rust end the process if there is not enough memory.
# Two of them have the length of an array of the user, which can be large without needing any
# memory: array/coercion.rs, `elements` and `object_elements` (pickle, `np.save`,
# `astype(str)` of objects), and core/src/datetimes/busday.rs, `holidays`.
import pickle
import rustynumpy as np

objects = np.broadcast_to(np.array(None), 2**40)
days = np.broadcast_to(np.datetime64("2000-01-01"), 2**40)
for function in lambda: pickle.dumps(objects), lambda: np.busdaycalendar(holidays=days):
    try:
        function()
    except MemoryError:
        print("MemoryError")
print("ok")
