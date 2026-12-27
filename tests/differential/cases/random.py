"""Differences that the generator for random numbers found."""

CASES = [
    # Seeds
    "np.random.bit_generator._int_to_uint32_array([1, 2])",
    "np.random.bit_generator._int_to_uint32_array(np.float64(2.0**40))",
    "np.random.bit_generator._int_to_uint32_array(np.timedelta64('NaT'))",
    "np.random.bit_generator._coerce_to_uint32_array(np.int8(-1))",
    "np.random.SeedSequence(5, pool_size=2**70)",
    "np.random.SeedSequence(5, pool_size=2**60)",
    "np.random.SeedSequence(5, pool_size='4')",
    "np.random.SeedSequence(5, pool_size=4.0)",
    "np.random.SeedSequence(5, pool_size=3, spawn_key=3)",
    "np.random.SeedSequence(5, n_children_spawned=2**32)",
    "np.random.SeedSequence(5, n_children_spawned=1.5).n_children_spawned",
    "np.random.SeedSequence(np.array(3, dtype=np.uint32), spawn_key=(1,))",
    "np.random.SeedSequence(np.array(3, dtype=np.uint32))",
    "np.random.SeedSequence(3).generate_state(True, np.uint64)",
    "np.random.SeedSequence(3).generate_state(None, np.uint64)",
    "np.random.SeedSequence(3).generate_state(None, np.int64)",
    "np.random.SeedSequence(3).spawn(2.0)",
    "np.random.SeedSequence(3, n_children_spawned=5).spawn(2**63 - 4)",
    "import pickle\npickle.loads(pickle.dumps(np.random.SeedSequence(3))).pool",
    """class Own(np.random.bit_generator.ISeedSequence):
    def generate_state(self, n_words, dtype=np.uint32):
        return [1] * n_words
[getattr(np.random, name)(Own()) for name in ("Philox", "MT19937")]""",
    """class Own(np.random.bit_generator.ISeedSequence):
    def generate_state(self, n_words, dtype=np.uint32):
        return [1] * n_words
np.random.PCG64(Own())""",
    """class Own(np.random.bit_generator.ISeedSequence):
    def generate_state(self, n_words, dtype=np.uint32):
        return [-1] * n_words
np.random.Philox(Own())""",
    # The state of bit generators
    "b = np.random.MT19937(3)\nt = b.state\nt['state']['pos'] = 2**40\nb.state = t",
    "b = np.random.MT19937(3)\nt = b.state\nt['state']['pos'] = 2**60\nb.state = t",
    "b = np.random.MT19937(3)\nt = b.state\nt['state']['key'] = [5, 6, 7]\nb.state = t",
    "b = np.random.MT19937(3)\nb.state = 'MT19937', [7] * 624, None",
    "b = np.random.MT19937(3)\nb.state = 'MT19937', [7] * 624, 3, 0, 0.5",
    "b = np.random.PCG64(3)\nt = b.state\nt['uinteger'] = 2**64\nb.state = t",
    "b = np.random.Philox(3)\nt = b.state\nt['state']['counter'] = [1, 2, 3, None]\nb.state = t",
    "b = np.random.Philox(3)\nt = b.state\ndel t['buffer_pos']\nb.state = t",
    "b = np.random.SFC64(3)\nt = b.state\nt['bit_generator'] = 'PCG64'\nb.state = t",
    "np.random.PCG64(3)._benchmark(True)",
    "np.random.PCG64(3).random_raw(True, output=False)",
    # What functions say about themselves
    "np.random.Generator.random()",
    "np.random.RandomState.rand()",
    "import inspect\nstr(inspect.signature(np.random.Generator.standard_exponential))",
    "np.random.RandomState.randint.__defaults__, np.random.Generator.multivariate_normal.__kwdefaults__",
    # Seeds, and sizes that are no shapes for `np.prod`
    "np.random.RandomState(Index(517))",
    "np.random.RandomState(np.array([[5]])).bytes(3)",
    "np.random.RandomState(3).randint(0, 20, b'257')",
    "np.random.RandomState(3).randint(0, 20, (Index(0), 2))",
    # Integers
    "np.random.default_rng(3).integers(5, dtype=float, endpoint=np.array([1, 2]))",
    "np.random.default_rng(3).integers(['5'], 7, dtype=np.uint16)",
    "np.random.default_rng(3).integers(5, [None], dtype=bool)",
    "np.random.default_rng(3).integers(5, 1, size=(2**32, 2**32))",
    # Samples from a population
    "r = np.random.RandomState(3)\nr.choice(5, 3, replace=False).flags.owndata",
    "r = np.random.RandomState(3)\nr.choice(5, 0, replace=False)\nr.random()",
    "np.random.RandomState(3).choice(2, '3')",
    "np.random.RandomState(3).choice(2, (2.0, 3), replace=False)",
    "np.random.default_rng(3).choice(2**63, 3)",
    "np.random.default_rng(3).choice(2**70, 3)",
    "np.random.default_rng(3).choice(2**70, 0)",
    "np.random.default_rng(3).choice(2**70, 1, replace=False)",
    "np.random.default_rng(3).choice(2**70, p=[0.5, 0.5])",
    # Parameters of distributions
    "np.random.bytes(2**60 + 1)",
    "np.random.default_rng(1).bytes(2**63 - 1)",
    "np.random.binomial(5**400, 1.5)",
    "np.random.default_rng(3).binomial(np.timedelta64(3, 's'), 4)",
    "np.random.noncentral_chisquare(df=0.0, nonc=10**400)",
    "np.random.default_rng(3).negative_binomial(b'1', 3)",
    "np.random.default_rng(3).negative_binomial('5', b'0.5')",
    "np.random.RandomState(3).hypergeometric(1, [2, 3], np.complex128(1))",
    "np.random.RandomState(3).multinomial(0, [], size=(1,) * 65)",
    "np.random.default_rng(3).multivariate_hypergeometric([], 0, size=(1,) * 65)",
    # Shuffling arrays whose elements share memory
    "x = np.lib.stride_tricks.as_strided(np.arange(9), (4, 3), (16, 8))\nnp.random.default_rng(1).shuffle(x)",
    "x = np.broadcast_arrays(np.arange(3), np.zeros((2, 3)))[0]\nnp.random.RandomState(1).shuffle(x)",
    "x = np.broadcast_arrays(np.arange(3), np.zeros((2, 3)))[0]\nnp.random.default_rng(1).shuffle(x, axis=1)",
    # The result is not defined, but memory outside of the arrays must not be read.
    "np.random.default_rng(3).integers(0, [], 1)",
]
