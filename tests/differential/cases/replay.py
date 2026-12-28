"""Small regressions found by replaying the NumPy 2.5.3 recordings."""

CASES = [
    # Unsized output descriptors need the integer's actual storage type.
    "np.concatenate([2**63], axis=None, dtype='S', casting='unsafe')",
    "np.concatenate([2**70], axis=None, dtype='U', casting='unsafe')",
    "np.concatenate([2**70, np.ones(1)], axis=None, dtype='V', casting='unsafe')",
    # A repeated index still selects multiple elements.
    "i = np.broadcast_to(np.array([[0], [1]], dtype='i2'), (2, 3))\nnp.arange(2)[i]",
]

CASES += [
    # A Python scalar contributes a class but no concrete descriptor.
    "np.linspace(np.array([1, 2], dtype='>f4'), 9, 7, retstep=True)",
    "np.linspace(np.array([1, 2], dtype='>f4'), 9, 0, retstep=True)",
    "np.linspace(np.array([1, 2], dtype='>f4'), np.array(9, dtype='>f4'), 7)",
]
