# it[start:] and it[:] = values ask for the number of operands first and convert the arguments afterwards. If that
# initialises the iterator again with fewer operands, there is a panic, or an element is stored in freed buffers.
import rustynumpy as np


def iterator():
    return np.nditer([np.zeros(3), np.zeros(3)], ["buffered"], [["readwrite"]] * 2, ["f4", "f4"], casting="unsafe")


def again():
    it.close()
    it.__init__(np.zeros(3), op_flags=["readwrite"])
    return 0


class Index:
    def __index__(self):
        return again()


class Value:
    def __float__(self):
        return float(again())


it = iterator()
for use in (lambda: it[Index():], lambda: it.__setitem__(0, Value())):
    it = iterator()
    try:
        use()
    except (ValueError, IndexError):
        pass  # refusing it is right
    except BaseException as error:
        print(type(error).__name__, error)
        break
else:
    print("ok")
