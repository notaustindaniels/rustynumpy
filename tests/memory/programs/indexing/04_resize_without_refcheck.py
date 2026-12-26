# With refcheck=False resize() frees the memory although other objects use it, and they have no way to notice:
# views, a.flat, iterators and memoryviews read and write memory that was freed.
import rustynumpy as np

uses = {
    "view": (lambda a: a[:5], lambda view: view.tolist()),
    "flat": (lambda a: a.flat, lambda flat: [int(flat[i]) for i in range(5)]),
    "nditer": (lambda a: np.nditer(a, ["external_loop"]), lambda it: it.value[:5].tolist()),
    "broadcast": (lambda a: np.broadcast(a, 0), lambda both: [int(next(both)[0]) for _ in range(5)]),
    "memoryview": (memoryview, lambda memory: memory[:5].tolist()),
}
for name, (prepare, use) in uses.items():
    a = np.arange(1000)
    user = prepare(a)
    try:
        a.resize(10**6, refcheck=False)
    except (ValueError, BufferError):
        pass  # refusing it would be fine
    assert use(user) == [0, 1, 2, 3, 4], name
print("ok")
