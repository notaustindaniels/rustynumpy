# As 02_mock_busdaycalendar.py, for np.broadcast (iter/broadcast.rs).
from unittest.mock import Mock
import rustynumpy as np

try:
    np.broadcast(Mock(spec=np.broadcast), np.zeros(3))  # any object is a 0-d array here
except (TypeError, ValueError):
    pass
print("ok")
