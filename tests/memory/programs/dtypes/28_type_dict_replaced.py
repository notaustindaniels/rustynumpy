# set_typeDict drops the old dict while it holds the lock of the variable for it. If the dict was
# the last thing that referred to an object whose __del__ makes a dtype by name, the thread waits
# for itself.
import rustynumpy as np, faulthandler

class Evil:
    def __del__(self):
        np.dtype('int8')
        done.append(1)

done = []
faulthandler.dump_traceback_later(20, exit=True)  # "Timeout" instead of waiting forever
set_type_dict = np._core.multiarray.set_typeDict
set_type_dict({**np.sctypeDict, 'x': Evil()})
set_type_dict(np.sctypeDict)
assert done == [1]
print('ok')
