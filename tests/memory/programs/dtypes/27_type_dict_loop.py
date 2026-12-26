# np.dtype(name) looks the name up in np.sctypeDict and goes on with what it finds there. Two names
# that stand for each other make it call itself until the stack is used up.
import rustynumpy as np

np.sctypeDict['x1'] = 'x2'
np.sctypeDict['x2'] = 'x1'
try:
    np.dtype('x1')
except (TypeError, RecursionError):
    print('ok')
