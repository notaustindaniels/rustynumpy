# isinstance() believes what an object says about its __class__, as unittest.mock does on purpose.
# np.is_busday and others ask that way for a busdaycalendar, and then read the fields of a calendar
# from the memory of whatever object it is.
import rustynumpy as np
from unittest import mock

class Fake:
    __slots__ = ()
    __class__ = np.busdaycalendar

day = np.datetime64('2020-01-01')
for calendar in Fake(), mock.Mock(spec=np.busdaycalendar):
    for use in np.is_busday, lambda *a, **k: np.busday_offset(*a, 1, **k), lambda *a, **k: np.busday_count(*a, day, **k):
        try:
            use(day, busdaycal=calendar)
        except TypeError:
            pass  # the right answer
        else:
            raise SystemExit('an object without anything was used as a calendar')
print('ok')
