# Loops over object arrays that hold themselves overflow the stack: the loop calls the operator of the
# element, which starts the same loop. Lists raise RecursionError (`Recursion::enter` in support/recursion.rs
# is only used for bool, int and float of an array, and for descriptions of dtypes).
import sys
import rustynumpy as np

cases = {
    "compare": lambda: a == a,
    "add": lambda: a + a,
    "negative": lambda: -a,
    "sum": lambda: a.sum(),
    "sort": lambda: np.sort(a),
    "dot": lambda: a.dot(a),
}
for name in sys.argv[1:] or cases:
    a = np.empty(2, object)
    a[0] = a[1] = a
    try:
        cases[name]()
    except (RecursionError, TypeError, ValueError):
        pass
print("ok")
