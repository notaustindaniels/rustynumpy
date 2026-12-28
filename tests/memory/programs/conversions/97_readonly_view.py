"""Clearing WRITEBACKIFCOPY must not detach the owner of a read-only view."""

import weakref

import rustynumpy as np


def view(readonly, broadcast, align):
    owner = np.arange(2.0)
    if readonly:
        owner.flags.writeable = False
    a = np.broadcast_to(owner, (2, 2)) if broadcast else owner.view()
    a.flags.writeable = False
    try:
        a.setflags(write=True, align=align, uic=False)
    except ValueError as exc:
        assert "Cannot make a non-writeable array writeable" in str(exc)
    else:
        raise AssertionError("the request must fail even on a writable buffer")
    assert not a.flags.writeable
    assert a.flags.aligned == (align is not False)
    return a, weakref.ref(owner)


for readonly in (False, True):
    for broadcast in (False, True):
        for align in (True, False, None):
            a, ref = view(readonly, broadcast, align)
            assert ref() is not None
            assert a.flat[1] == 1
print("ok")
