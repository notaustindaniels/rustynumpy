# Shows memory that nobody has written. Without a `count`, np.fromfile creates an array as large as
# the size of the file says, and ignores how much it could read then. Files of the kernel say 4096
# bytes, but have less. (The same happens if another process truncates the file at this moment.)
import rustynumpy as np

path = "/sys/devices/system/cpu/online"
with open(path, "rb") as file:
    content = file.read()
result = np.fromfile(path, "u1").tobytes()
print(len(content), len(result), result[:40])
assert result.rstrip(b"\0") == content
print("ok")
