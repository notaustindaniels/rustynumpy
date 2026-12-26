# A mock crashes the interpreter: `isinstance` believes the `__class__` of `Mock(spec=...)`, and then the
# fields of a busdaycalendar are read from an object that is none (busday.rs).
from unittest.mock import Mock
import rustynumpy as np

try:
    np.is_busday("2020-01-01", busdaycal=Mock(spec=np.busdaycalendar))
except TypeError:
    print("ok")
