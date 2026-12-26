# Panics: `.item()` and `format()` expect that every scalar has a dtype. Python classes that derive from the
# abstract scalar types have none (scalar/methods.rs item, scalar/text.rs format).
import sys
import rustynumpy as np

class Metre(float, np.floating):
    pass

class Other(np.floating, float):
    pass

cases = {
    "item": lambda: Metre(1.5).item() == 1.5,
    "format": lambda: format(Other(1.5), ".2f") == "1.50",
}
for name in sys.argv[1:] or cases:
    try:
        assert cases[name](), name
    except TypeError:
        pass
print("ok")
