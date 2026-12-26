"""The objects and functions of `numpy.random` as Python code sees them: arguments, errors, states,
pickles and names."""

import pytest

from conftest import compiled, lines, same_line

compiled("numpy.random")
SETUP = "from random_setup import names ;; globals().update(names(np)) ;; "


def check(line, late):
    same_line(SETUP + line, late)


@lines(r"""
PCG64(S([1,2,3,4])).state
PCG64(S(np.arange(4,dtype='u8'))).state
PCG64(S(3))
MT19937(S([1]*624)).state['state']['key'][:3]
MT19937(S([1]*20)).state['state']['key'][:3]
MT19937(S(np.arange(624,dtype='f8'))).state['state']['key'][:3]
MT19937(S(['a']*624)).state['state']['key'][:3]
MT19937(S([-1]*624)).state['state']['key'][:3]
MT19937(S([2**32]*624)).state['state']['key'][:3]
MT19937(S(None))
Philox(S([1,2])).state
Philox(S([1])).state
Philox(S([1,-1])).state
Philox(S([1,2**64])).state
Philox(S([1,'a'])).state
Philox(S([1,1.5])).state
SFC64(S([1,1.5])).state
MT19937(1).jumped('a')
MT19937(1).jumped(1.5)
MT19937(1).jumped(2**70)
MT19937(1).jumped(-3).state['state']['key'][:3]
MT19937(1).jumped(0).state['state']['key'][:3]
MT19937(1).state['state']['key'][:3]
MT19937(1).jumped(None)
st(MT19937(1),pos='a')
st(MT19937(1),pos=2**40)
st(MT19937(1),pos=1.5)['state']['pos']
st(MT19937(1),key=[1,2])
st(MT19937(1),key=list(range(700)))['state']['key'][-3:]
st(MT19937(1),key=[-1]*624)
st(MT19937(1),key=[2**33]*624)
st(MT19937(1),key=[2**65]*624)
st(MT19937(1),key=[1.5]*624)['state']['key'][-3:]
st(MT19937(1),key=np.arange(624.))['state']['key'][-3:]
st(MT19937(1),key=np.arange(624)-3)['state']['key'][-3:]
st(MT19937(1),key=np.arange(20))
st(MT19937(1),key=None)
st(MT19937(1),key=np.array([[1.0]*2]*624))
st(MT19937(1),bit_generator='x')
MT19937(1).__setstate__(('MT19937',1))
setattr(MT19937(1),'state',('MT19937',[3]*624,7))
setattr(MT19937(1),'state',('MT19937',[3]*624,7,1,2))
setattr(MT19937(1),'state',('MT19937',[3]*624,7,1))
setattr(MT19937(1),'state',('MT1993',[3]*624,7))
setattr(MT19937(1),'state',())
setattr(MT19937(1),'state',[])
st(Philox(1),counter=[1,2,3])
st(Philox(1),counter=[1,2,3,'a'])
st(Philox(1),counter=[1,2,3,-1])
st(Philox(1),counter=[1,2,3,4,5])
st(Philox(1),key=[1])
st(Philox(1),buffer=[1])
st(Philox(1),buffer_pos=7)
st(Philox(1),buffer_pos=2**31)
st(Philox(1),has_uint32=5)
st(SFC64(1),state=[1,2,3])
st(SFC64(1),state=[1,2,3,4])
st(SFC64(1),state=7)
st(SFC64(1),state=[1,2,3,-4])
st(SFC64(1),state=[1,2,3,2.5])
st(SFC64(1),state=np.array([1.0]*4))
st(SFC64(1),state='a')
st(SFC64(1),bit_generator='a')
st(PCG64(1),bit_generator='a')
st(Philox(1),bit_generator='a')
st(PCG64(1),state=5.5)
st(PCG64(1),inc=4)
PCG64(1).advance(-1).state
PCG64(1).advance(2**130+1).state
PCG64(1).advance(None)
PCG64(1).jumped(None)
PCG64(1).jumped(-1).state
PCG64(1).jumped('7').state
Philox(1).advance(1.5)
Philox(1).advance(-1).state
Philox(1).jumped(1.5)
Philox(1).jumped('a')
Philox(1).jumped(-2).state
Philox(key=5).seed_seq
Philox(key=5).spawn(2)
Philox(key=5,counter=np.array([1,2,3,4])).state
Philox(key=5,counter=[1,2,3])
Philox(key=5,counter=[[1,2],[3,4]])
Philox(key=np.array(7)).state
Philox(key=[1.7,2.2]).state
Philox(key=['1','2']).state
Philox(key=5.5).state
Philox(key=True).state
PCG64(1).random_raw((2,3))
PCG64(1).random_raw(3,output=False)
PCG64(1).random_raw((2,3),False)
PCG64(1).random_raw(-5,False)
PCG64(1).random_raw(None)
PCG64(1).random_raw(())
PCG64(1).random_raw(output=np.array([1,2]))
type(PCG64(1).random_raw())
PCG64(1).cffi
PCG64(1).__getstate__()
PCG64(1).__reduce__()
PCG64(1).__setstate__(3)
PCG64(1).__setstate__((1,))
PCG64(1).__setstate__((1,2))
PCG64(1).__setstate__({})
type(PCG64(b.SeedlessSeedSequence()))
SFC64(b.SeedlessSeedSequence())
PCG64(S(np.arange(4,dtype='u8'))).spawn(2)
PCG64(S(np.arange(4,dtype='u8'))).seed_seq.v
BitGenerator.state.__get__(PCG64(1))
BitGenerator.__new__(BitGenerator).capsule
BitGenerator.__new__(BitGenerator).lock
BitGenerator.__new__(BitGenerator).spawn(1)
BitGenerator.__new__(BitGenerator).state
setattr(BitGenerator.__new__(BitGenerator),'state',3)
BitGenerator.__new__(BitGenerator).__reduce__()
Generator(BitGenerator.__new__(BitGenerator))
RandomState(BitGenerator.__new__(BitGenerator))
type('F',(BitGenerator,),{})().state
type('F',(BitGenerator,),{})(5).seed_seq
type('F',(BitGenerator,),{})(5).capsule
Generator(type('F',(BitGenerator,),{})(5))
type('F',(BitGenerator,),{})(5).spawn(2)
type('P',(PCG64,),{})(5).state
type('P',(PCG64,),{})(5).jumped()
Generator.__new__(Generator)
Generator.__new__(Generator).random()
Generator.__new__(Generator).bit_generator
RandomState.__new__(RandomState)
SeedSequence.__new__(SeedSequence).state
SeedSequence.__new__(SeedSequence)
SeedSequence.__new__(SeedSequence).pool
SeedSequence.__new__(SeedSequence).generate_state(3)
SeedSequence.__new__(SeedSequence).spawn(1)
SeedSequence(5).spawn(2)
[x.state for x in SeedSequence([1,2,3],spawn_key=(5,)).spawn(2)]
SeedSequence(5,n_children_spawned=-1)
SeedSequence(5,n_children_spawned=2**32)
SeedSequence(np.arange(3)).state
SeedSequence(range(3)).state
SeedSequence(5,pool_size=8).generate_state(5)
SeedSequence(5,pool_size=2**70)
SeedSequence(5,pool_size=True)
SeedSequence(5).generate_state((2,3))
SeedSequence(5).generate_state((2,))
SeedSequence(5).generate_state([2],'u8')
SeedSequence(5).generate_state(2.0)
SeedSequence(5).generate_state('a','u8')
SeedSequence(5).generate_state(2**70)
SeedSequence(5).generate_state(2,'foo')
SeedSequence(5).generate_state(None)
SeedSequence(True).state
SeedSequence(2**200).state
SeedSequence([1,2**200,'0x10','7']).pool
SeedSequence('5').pool
SeedSequence({1}).pool
SeedSequence([1.5]).pool
SeedSequence([None]).pool
SeedSequence([1,'x']).pool
SeedSequence([1,'0xg']).pool
SeedSequence([1,'7x']).pool
SeedSequence(['٣']).pool
SeedSequence(np.array(5)).pool
SeedSequence(np.array(5.5)).pool
SeedSequence(np.array([1,2],dtype='u4')).pool
SeedSequence(np.array([[1,2]],dtype='u4')).pool
SeedSequence(np.array(5,dtype='u4')).pool
SeedSequence(np.array([],dtype='f4')).pool
SeedSequence(np.array([5,6],dtype='O')).pool
SeedSequence(5,spawn_key='12').pool
SeedSequence(5,spawn_key=('a',)).pool
SeedSequence(5,spawn_key=(2**80,)).pool
SeedSequence(5,spawn_key=(-1,))
isinstance(SeedSequence(5), b.ISeedSequence), isinstance(b.SeedlessSeedSequence(), b.ISpawnableSeedSequence), isinstance(b.SeedlessSequence(), b.ISeedSequence)

# late: needs Y3
st(PCG64(1),state=np.float64(5))
st(PCG64(1),state=np.uint64(5))
PCG64(1).advance(np.int64(3)).state
PCG64(1).jumped(np.int64(3)).state
Philox(1).advance(np.int64(3)).state
Philox(1).jumped(np.int64(3)).state
Philox(key=5,counter=np.float64(3)).state
SeedSequence(np.int64(5)).state
SeedSequence(5,pool_size=np.int64(5))
SeedSequence(5).generate_state(np.int64(3))
SeedSequence([True, np.uint8(3)]).pool
""")
def test_seeds_and_states(line, late):
    """Seed sequences, bit generators and their states."""
    check(line, late)


@lines(r"""
E(object,1,(1,))
E(object,0x82a3537,(1,))
E(object,0x82a3537,None)
E(3,0x82a3537,None)
E(int,0x82a3537,None)
E('a','b',None)
E(1,2)
E(1,2,3,4)
E(1,2,__pyx_state=())
E(1,2,x=())
E(__pyx_type=object,__pyx_checksum=0x82a3537,__pyx_state=(1,))
E.__module__, E.__name__, E.__doc__, E.__text_signature__, E.__self__, E.__qualname__
g.uniform([1,2],[3,4,5])
g.uniform([0,2],[float('inf'),3])
g.uniform([-1e308],[1e308])
g.uniform([float('inf')],[float('inf')])
g.uniform(-1e308,1e308)
r.uniform([-1e308],[1e308])
g.uniform([1],[0.])
g.uniform(1,0)
r.uniform(1,0)
g.negative_binomial([1e300],[1e-300])
g.negative_binomial(1e300,1e-300)
g.negative_binomial([1,2],[.5,.4,.3])
g.triangular([1,2],3,[4,5,6])
g.triangular([1,2],[3,4,5],[4,5,6])
g.triangular([1,2],[0,4],[4,6])
g.triangular([1],[2],[1])
g.triangular([1],[1],[1])
g.triangular(1,1,1)
g.hypergeometric([1,2],[3,4,5],2)
g.hypergeometric([1,2],[3,4],[2,3,4])
g.hypergeometric(10**9,1,1)
g.hypergeometric([10**9],1,1)
g.hypergeometric(1,1,3)
g.hypergeometric(1.5,2.5,3.5)
g.hypergeometric(2**62,2**62,5)
r.hypergeometric(2**62,2**62,5)
r.hypergeometric([2**62],2**62,5)
g.hypergeometric(-5,3,-5)
g.hypergeometric(np.array(5.),3,5)
g.integers([1,2],[3,4,5])
g.integers([1,2],[3,4,5],dtype='i1')
g.integers([1,2],5,size=3)
g.integers([[1],[2]],5,size=(2,1,1))
g.integers([1,2],5,size=(1,))
g.integers([1,2,3],5,size=(3,1),dtype='i2')
g.integers(np.array([[1,2],[3,4]],dtype='u8',order='F'),2**64-1, dtype='u8')
g.integers(np.array([[1,200],[3000,40000]],dtype='f8',order='F'),2**62)
g.integers([.2],[.9],dtype='i1')
g.integers([.2],[.9])
g.integers([.2],[.9],dtype=bool)
g.integers([float('nan')],[3.],dtype='i1')
g.integers([float('nan')],[3.])
g.integers([1],[float('inf')])
g.integers(float('nan'),3)
g.integers(1,float('inf'))
g.integers(1j,3)
g.integers('5','7')
g.integers(['5'],['7'])
g.integers(['5'],['7'],dtype='i1')
g.integers([1,2**70],3)
g.integers([2],[2**70])
g.integers([2],[1])
g.integers([0],[0])
g.integers([0,1],[0,1])
g.integers([0],[-1],endpoint=True)
g.integers([1],[0],endpoint=True)
g.integers([0],[2**63])
g.integers([0],[2**63],endpoint=True)
g.integers([5],np.array([0],dtype='u8'))
g.integers(None,3)
g.integers(3,None,dtype=None)
g.integers(3,dtype='>i4')
r.randint(3,dtype='>i4')
g.integers(3,dtype='S3')
r.randint(3,dtype='M8')
g.integers(3,dtype=int)
g.integers(3,dtype=bool)
g.integers(1,dtype=bool)
g.integers([3],dtype=int)
g.integers(3,size=0)
g.integers(-3,size=(0,2))
g.integers(-3,size=(0,-2))
g.integers(3,size=(-1,2))
g.integers(-3,size=(-1,2))
g.integers(3,size=2.5)
g.integers(3,size=0.)
g.integers(3,size=[])
g.integers(3,size=np.array([2,2]))
g.integers(-3,size=1.5)
g.integers([[1,2],[3]],3)
g.integers(True)
g.integers(2**63,dtype='i8')
g.integers(2**64,dtype='u8')
g.integers(2**64+1,dtype='u8')
g.integers(-1,5,dtype='u8')
g.integers(5,2,dtype='u8')
g.integers(0,0)
g.integers(0,-1,endpoint=True)

# late: needs Y3
g.integers(3,dtype=np.int32)
g.permutation(np.uint64(5)), r.permutation(np.uint64(5))
g.permutation(np.uint8(5)), r.permutation(np.int32(5))
""")
def test_integers_and_checks(line, late):
    """Integers, and parameters that depend on each other."""
    check(line, late)


@lines(r"""
# late: needs F-object
Philox(key=np.array([1,2],dtype='O')).state
g.integers([1,2**70],3,dtype='i1')
g.integers([-2**70],3,dtype='i1')
g.integers([2],[2**70],dtype='i1')

# late: needs Y3
SeedSequence(np.array(['5','6'])).pool
SeedSequence(5,spawn_key=np.arange(3)).state
g.integers([1j],3)

# late: needs W-reduce
PCG64(1).random_raw(1.7,False)
PCG64(1).random_raw('a',False)
PCG64(1).random_raw([2,'a'],False)
g.integers(-3,size='a')
g.integers(3,size='a')
g.integers(-3,size=np.array(['a']))

# late: needs numpy/__init__.py
r.permutation(2**70)
g.permutation(2**70)
g.integers(5,size=(2,'a'))

# late: needs W-compare
g.integers([1j],3,dtype='i1')

# late: needs W-datetime
g.integers(np.array([1,2],dtype='M8[s]'),3)
g.integers(np.array([1,2],dtype='m8[s]'),3, dtype='i1')
g.integers(np.array(5,dtype='M8[s]'),30)
""")
def test_other_packages(line, late):
    """What needs more than this package."""
    check(line, late)


def test_positions_out_of_bounds():
    """NumPy accepts these positions and then reads what is behind the arrays."""
    from random_setup import names

    import conftest

    n = names(conftest.np())
    for change in ({"pos": 625}, {"pos": -1}):
        with pytest.raises(ValueError, match="between 0 and 624"):
            n["st"](n["MT19937"](1), **change)
    with pytest.raises(ValueError, match="must not be negative"):
        n["st"](n["Philox"](1), buffer_pos=-1)


@lines(r"""
g.beta()
g.beta(1)
g.beta(1,2,3,4)
g.beta(1,2,x=3)
g.beta(1,2,b=3)
g.beta(1,b=2)
g.beta(b=1,a=2)
g.beta(b=1)
g.beta(1,2,**{'size':2})
type(g).beta()
type(g).beta(g)
type(g).beta(g,1,2)
type(r).beta()
Generator()
Generator(1)
Generator(1,2)
Generator(x=1)
Generator(bit_generator=PCG64(3)).random()
Generator(PCG64)
RandomState(1,2)
RandomState(seed=5).random()
RandomState(x=5)
RandomState(PCG64(5)).random()
RandomState('a')
RandomState(-1)
RandomState(2**32)
RandomState([1,-1])
RandomState([]).random()
RandomState([[1,2]])
RandomState(1.5)
RandomState(PCG64)
RandomState(MT19937(1)).get_state()
g.spawn()
g.spawn(-1)
g.spawn('a')
g.spawn(0)
[x.random() for x in g.spawn(2)]
[type(x) for x in type('Sub',(Generator,),{})(PCG64(5)).spawn(2)]
g.spawn(2**40)
Generator(MT19937(S([1]*624))).spawn(1)
g.standard_exponential(method='x')
g.standard_exponential(method=None)
g.standard_exponential(dtype='f4',method='inv')
g.standard_exponential(3,'f8','zig',np.zeros(3))
g.standard_normal(dtype='f2')
g.standard_gamma(-1)
g.standard_gamma([-1.0,2])
g.standard_gamma([-1.0,2],dtype='f4')
g.standard_gamma(1,dtype='i4')
g.random(dtype=[('a','f8')])
g.shuffle()
g.shuffle([1,2,3],axis=1)
g.shuffle([1,2,3],1.5)
g.shuffle((1,2,3))
g.shuffle({1,2})
g.shuffle(np.array(5))
r.shuffle(np.array(5))
r.shuffle([1,2,3],0)
g.permutation(np.array(5))
g.permutation(np.array(5.0))
g.permutation(np.array([1,2,3]),axis=1.5)
r.permutation(np.array(5))
r.permutation(np.array(5.0))
g.permutation('abc')
g.multinomial(5,.5)
g.dirichlet()
g.bytes(2**70)
r.bytes(-1)
r.rand(2,'a')
r.rand((2,3))
r.rand(size=3)
r.randn(2.5)
r.randn(-1)
r.random(3)
r.random(size=(2,))
r.random_sample(1,2)
r.random_integers(5)
r.random_integers(1,5,3)
r.random_integers(5,1)
r.random_integers('5')
r.random_integers(1.7,4.2)
r.random_integers('a')
r.random_integers(None)
r.random_integers(-1)
r.random_integers(2**63-1)
r.tomaxint((2,3))
r.tomaxint(1,2)
r.randint(1)
r.randint(0)
r.randint(2**31)
r.randint(5,size=2,dtype=bool)
r.randint(2,dtype=bool)
r.randint(5,1)
r.randint(-1,5,dtype='u1')
r.randint(5,dtype='f4')
r.randint(5,dtype='nonsense')
r.seed('a')
r.seed(None)
r.seed(2**32)
r.seed([2**32])
r.seed(1.5)
r.seed([[1]])
r.seed(np.array([1,2]))
r.seed([1,2]) ;; r.random()
RandomState(PCG64(1)).seed(5)
r.get_state(False)
r.get_state(True)
r.get_state(legacy='x')
RandomState(PCG64(1)).get_state()
RandomState(PCG64(1)).get_state(legacy=False)
r.set_state(3)
r.set_state({})
r.set_state({'bit_generator':'MT19937','state':{'key':[1]*624,'pos':3}}) ;; r.get_state()
r.set_state({'bit_generator':'MT19937','state':{'key':[1]*624,'pos':3},'has_gauss':1,'gauss':2.5}) ;; [r.standard_normal(), r.standard_normal()]
r.set_state({'bit_generator':'PCG64','state':{}})
r.set_state(('MT19937',))
r.set_state(('MT19937',[1]*624))
r.set_state(('MT19937',[1]*624,3)) ;; r.get_state()
r.set_state(('MT19937',[1]*624,3,1))
r.set_state(('MT19937',[1]*624,3,1,2.5)) ;; r.standard_normal()
r.set_state(['MT19937',[1]*624,3,1,2.5]) ;; r.standard_normal()
r.set_state(('MT19937',[1]*624,3,'a',2.5))
r.set_state(('MT19937',[1]*624,3,1,'a'))
r.set_state(('MT19937',[1]*624,3,7,2.5)) ;; [r.get_state(), r.standard_normal(), r.get_state()]
r.set_state(('PCG64',[1]*624,3,1,2.5))
r.set_state(())
r.set_state({'bit_generator':'MT19937','state':{'key':[1]*624,'pos':3},'has_gauss':'a','gauss':2.5})
r.standard_normal() ;; s = r.get_state() ;; a = r.standard_normal() ;; r.set_state(s) ;; (a, r.standard_normal())
r.__getstate__()
r.__setstate__(r.__getstate__())
r.__reduce__()[2]
g.__getstate__()
g.__setstate__(3)
g.__setstate__(PCG64(7).state) ;; g.random()
g.__reduce__()[0].__name__, g.__reduce__()[2]
str(g), str(r), repr(g).split(' at 0x')[0], repr(r).split(' at 0x')[0]
repr(g) == f'Generator(PCG64) at 0x{id(g):X}'
str(type('Sub',(Generator,),{})(SFC64(5)))
str(RandomState(Philox(1)))
g.bit_generator = 3
del g.bit_generator
g._bit_generator = 3 ;; g.bit_generator
del g._bit_generator ;; g.bit_generator
r._bit_generator is r._bit_generator
r.bit_generator
g.x = 3
r.x = 3
g._poisson_lam_max, r._poisson_lam_max
default_rng(5).random()
default_rng([1,2]).random()
default_rng(g) is g
default_rng(g.bit_generator).bit_generator is g.bit_generator
default_rng(r).bit_generator is r._bit_generator
default_rng(SeedSequence(5)).random()
default_rng(b.SeedlessSeedSequence())
default_rng('a')
default_rng(-1)
default_rng(1.5)
default_rng(1,2)
default_rng(seed=3).random()
default_rng(x=3)
default_rng(PCG64)
default_rng(True).random()
str(default_rng())
pickle.loads(pickle.dumps(g)).random() == g.random()
[pickle.loads(pickle.dumps(x, 2)).random_raw(3) for x in (PCG64(1),PCG64DXSM(1),MT19937(1),Philox(1),SFC64(1))]
copy.deepcopy(g).random(), copy.copy(g).random(), g.random()
copy.deepcopy(r).random(), r.random()
r.standard_normal() ;; a = pickle.loads(pickle.dumps(r)) ;; (a.standard_normal(), r.standard_normal(), a.get_state())
g.spawn(2) ;; a = pickle.loads(pickle.dumps(g)) ;; [x.random() for x in a.spawn(2)]
pickle.loads(pickle.dumps(SeedSequence(5,spawn_key=(1,2),pool_size=6,n_children_spawned=3))).state
g.negative_binomial(0,.5)
g.negative_binomial(float('nan'),.5)
g.negative_binomial(5,0)
r.negative_binomial(5,0)
r.negative_binomial(5,1)
r.negative_binomial(-5,1)
r.negative_binomial([5,0],.5)
g.binomial(5,2)
g.binomial(-5,.2)
g.binomial([-5],.2)
g.binomial(5.7,.2)
g.binomial([5.7],.2)
g.binomial([5,6],[.1,float('nan')])
r.binomial(2**62,.5)
r.binomial(2**63,.5)
r.binomial(5,.5,size=2**70)
r.binomial([5.5],.5)
g.poisson(-1)
g.poisson(1e19)
g.poisson([1e19])
g.poisson(float('nan'))
r.poisson([1,-1])
g.zipf(1)
g.zipf([1.0,2])
g.zipf(float('nan'))
r.zipf(1)
g.geometric(0)
g.geometric(1.1)
g.geometric([0.0])
r.geometric(0)
g.logseries(1)
g.logseries(0)
r.logseries(-1)
r.logseries([0.0,.5])
g.normal(0,-1)
g.normal(0,[-1.0])
g.normal(0,-0.0)
r.normal(0,-0.0)
r.normal(0,[-0.0])
g.vonmises(0,-1)
g.wald(0,1)
g.wald([1.0],[0.0])
g.f(0,1)
g.noncentral_f(1,1,-1)
g.chisquare(0)
g.beta(0,1)
g.beta([1.0],[-1.0])
r.beta(0,1)
r.hypergeometric(1,1,0)
r.hypergeometric([1],1,0)
r.hypergeometric(1,1,3)
r.hypergeometric(-1,1,0)
g.hypergeometric(1,1,0)
g.hypergeometric([1,2],1,[1,5])
g.triangular(2,1,3)
g.triangular(1,4,3)
g.triangular([2,1],1,3)
g.multivariate_hypergeometric([1,2],2**70)
g.multivariate_hypergeometric([1,2],1,(2,'a'))
g.standard_normal((2**40,2**40))
g.random(2**62)
g.random(-1)
g.random((2,-1))
g.random('a')
g.normal(size='a')
g.normal(1,2,-1)
g.normal(size=2**70)
g.integers(1)
g.integers(high=5)
g.integers()
g.integers(5,endpoint=True,size=4)
g.integers(5,endpoint='a',size=4)
g.integers(5,9,None,'i8',True)
g.choice()
g.binomial(2**70, 2.0)
r.binomial(2**70, 2.0)
g.beta(-1, 10**400)
g.beta(10**400, 1j)
g.noncentral_f(-1, 10**400, 'a')
g.normal(10**400, [1j])
r.normal(10**400, [1j])
g.hypergeometric(2**70, 'a', 3)
g.binomial(b'1', -1)
r.binomial(b'1', -1)
g.negative_binomial('3', np.array('0.5'))
g.negative_binomial(b'3', '0.5', size=3)
g.negative_binomial('3', '1.5')
r.negative_binomial('3', 0.5)
g.multinomial(3, [[0.5, 0.5], [0.5, 0.5]], size=(2**40, 2**40))
g.integers([[5]], b'1', dtype='i4')
g.integers([[5]], b'1', dtype='u4')
g.integers([5], np.array([3], 'M8[s]'), dtype='i2')
g.integers([5], np.array([3], 'M8[s]'), dtype='i1')
random.beta()
random.beta(1)
random.beta(1,2,3,4)
random.seed(1,2)
random.seed(x=3)
random.seed(seed=3)
random.sample(1,2)
random.ranf(size=2,x=3)
random.set_bit_generator()
random.get_bit_generator(3)
random.random_sample.__self__ is M._rand
M._rand.random.__self__ is M._rand
random.seed.__self__
""")
def test_arguments(line, late):
    """Arguments and errors of the generators and of the functions."""
    check(line, late)


@lines(r"""
[(m.__name__, sorted(n for n in dir(m) if not n.startswith('missing'))) for m in modules]
[m.__doc__ for m in modules]
[(m.__name__, n, facts(getattr(m, n))) for m in modules[:-1] for n in dir(m) if type(getattr(m, n)).__name__ == 'cython_function_or_method']
[(n, facts(getattr(M, n))) for n in dir(M) if callable(getattr(M, n)) and not isinstance(getattr(M, n), type)]
[(t.__name__, n, facts(t.__dict__[n])) for t in (Generator, RandomState, BitGenerator, PCG64, PCG64DXSM, MT19937, Philox, SFC64, SeedSequence, b.SeedlessSeedSequence) for n in sorted_public(t) if n in t.__dict__ and n not in ('__reduce__', '__setstate__') and callable(t.__dict__[n]) and 'slot' not in type(t.__dict__[n]).__name__ and n != '__new__']
[(t.__name__, [n for n in sorted_public(t) if n != '__module__']) for t in (Generator, RandomState, BitGenerator, PCG64, PCG64DXSM, MT19937, Philox, SFC64, SeedSequence, b.SeedlessSeedSequence)]
[(t.__name__, n, signature(getattr(t, n))) for t in (Generator, RandomState, SeedSequence, PCG64, MT19937, Philox, SFC64) for n in sorted_public(t) if type(getattr(t, n)).__name__ == 'cython_function_or_method' and n not in ('generate_state', 'integers', 'random', 'standard_exponential', 'standard_gamma', 'standard_normal')]
[(t.__name__, t.__module__, t.__qualname__, t.__doc__, [c.__name__ for c in t.__mro__]) for t in (Generator, RandomState, BitGenerator, PCG64, PCG64DXSM, MT19937, Philox, SFC64, SeedSequence, b.SeedlessSeedSequence, b.ISeedSequence, b.ISpawnableSeedSequence)]
Generator.beta.__code__.co_varnames, Generator.beta.__defaults__, Generator.permuted.__kwdefaults__, Generator.normal.__defaults__
Generator.beta.__class__.__name__, type(g.beta).__name__, type(random.seed).__name__, type(random.beta).__name__
type(Generator.beta).__module__, Generator.beta.__module__, random.seed.__module__, repr(type(Generator.beta))
f = M.seed ;; old = f.__module__ ;; f.__module__ = 'x' ;; a = f.__module__ ;; f.other = 3 ;; b = f.__dict__.copy() ;; del f.other ;; f.__module__ = old ;; (a, b, f.__module__)
Generator.random.__name__, g.random.__name__, g.random.__self__ is g, g.random.__func__ is Generator.random
sorted(G.__test__), sorted(M.__test__), sorted(b.__test__)
G.__test__ == {}, M.__test__ == {}
Generator.__init__.__doc__, Generator.bit_generator.__doc__, BitGenerator.state.__doc__, BitGenerator.lock.__doc__
Generator.__dictoffset__, Generator.__weakrefoffset__ > 0, RandomState.__dictoffset__
type('A', (Generator,), {})(PCG64(1)).random()
type('A', (Generator,), {'shuffle': lambda self, x, axis=0: x.fill(7)})(PCG64(1)).permuted([1, 2]).tolist()
type('A', (Generator,), {'shuffle': lambda self, x, axis=0: x.fill(7)})(PCG64(1)).permuted([[1, 2], [3, 4]]).tolist()
type('A', (Generator,), {'shuffle': lambda self, x, axis=0: x.fill(x.ndim)})(PCG64(1)).permuted(np.arange(12).reshape(3, 4)[:, ::2]).tolist()
type('A', (RandomState,), {})(1).random()
type('A', (RandomState,), {'random_sample': lambda self, size=None: 7})(1).random()
type('A', (RandomState,), {'random_sample': lambda self, size=None: size})(1).rand(2, 3)
type('A', (Generator,), {'integers': lambda self, *a, **k: np.array([1, 2], dtype='u4')})(PCG64(1)).bytes(7)

# late: needs numpy/__init__.py
[(t.__name__, n, signature(getattr(t, n))) for t in (Generator, RandomState, SeedSequence, PCG64, MT19937, Philox, SFC64) for n in sorted_public(t) if type(getattr(t, n)).__name__ == 'cython_function_or_method']
""")
def test_names_and_signatures(line, late):
    check(line, late)


def test_wrong_objects():
    """Nothing but a generator is taken for one. NumPy keeps the object and may crash later."""
    import numpy.random as random

    with pytest.raises(AttributeError, match="'int' object has no attribute 'capsule'"):
        random.set_bit_generator(3)
    assert isinstance(random.get_bit_generator(), random.MT19937)
    for call in (lambda: random.Generator.beta(1, 2, 3), lambda: random.RandomState.beta(random.default_rng(), 1, 2)):
        with pytest.raises(TypeError, match="descriptor 'beta' for .* objects doesn't apply to"):
            call()


@lines(r"""
g.uniform(bad, 1)
g.uniform(1, bad)
r.uniform(bad, bad)
g.beta(bad, 1)
g.beta(1, bad)
g.standard_gamma(bad)
g.poisson(bad)
g.triangular(bad, 1, 2)
g.triangular(1, 2, bad)
g.hypergeometric(bad_int, 1, 1)
g.hypergeometric(1, 1, bad_int)
r.hypergeometric(1, bad_int, 1)
g.binomial(bad_int, 0.5)
r.binomial(bad_int, 0.5)
g.integers(bad_int)
r.negative_binomial(1, bad)
a = [] ;; a.append(a) ;; SeedSequence(a)
SeedSequence([[1], 2])
SeedSequence(range(5), spawn_key=(1,)).generate_state(3)
g.shuffle(Items()) ;; g.random()
x = Items() ;; g.shuffle(x) ;; x.items
x = Items() ;; r.shuffle(x) ;; x.items
x = Sub((4,), "i8") ;; x[...] = 7 ;; type(g.permutation(x)).__name__
x = Sub((4,), "i8") ;; x[...] = 7 ;; type(r.permutation(x)).__name__
x = Sub((4,), "i8") ;; x[...] = [1, 2, 3, 4] ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = Sub((4, 2), "O") ;; x[...] = [[1, 2], [3, 4], [5, 6], [7, 8]] ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = Sub((4,), "i8") ;; x[...] = [1, 2, 3, 4] ;; type(g.permuted(x)).__name__, type(g.permuted(x, out=np.zeros(4))).__name__
x = Sub((4,), "i8") ;; g.permuted([1, 2, 3, 4], out=x)
x = Sub((4,), "f8") ;; g.random(out=x) is x, x.tolist()
type(g.beta(Sub((4,), "f8") * 0 + 1, 1)).__name__
x = np.array([(1, 2), (3, 4), (5, 6), (7, 8)], [("a", "i8"), ("b", "i4")]) ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = np.array([(1, 2), (3, 4), (5, 6), (7, 8)], [("a", "O"), ("b", "i4")]) ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = [(1, 1), (2, 2), (3, 3), (4, 4)] ;; [g.shuffle(x), x, r.shuffle(x), x]
x = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]).T ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = np.array([1, 2, 3, 4, 5, 6])[::2] ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = np.array([1, 2, 3, 4], "c8") ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = np.array(["a", "bcd", "ef"], "S3") ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = np.array([1, 2, 3, 4], ">i2") ;; [g.shuffle(x), x.tolist(), r.shuffle(x), x.tolist()]
x = np.array([1, 2, 3, 4], "O").view(Sub) ;; g.shuffle(x) ;; x.tolist()
x = np.array([1, 2, 3, 4], "O").view(Sub) ;; r.shuffle(x) ;; x.tolist()
x = Sub((3,), "O") ;; x[...] = [1, 2, 3] ;; r.shuffle(x) ;; x.tolist()
r.choice([None], replace=True) is None
r.choice(2, (), replace=False).shape
r.choice(2, (), replace=True, p=[0.1, 0.9]).shape
r.choice(6, (2, 3), replace=False, p=[0.1, 0.1, 0.1, 0.1, 0.4, 0.2]).shape
r.choice([], 10)
r.choice(3, (2**40, 2**40), replace=False, p=[0.5, 0.5, 0])
g.choice(3, (2**40, 2**40), replace=False, p=[0.5, 0.5, 0])
r.choice(3, (-1, -1), replace=False, p=[0.5, 0.5, 0])
g.choice(3, (-1, -1), replace=False, p=[0.5, 0.5, 0])
g.dirichlet([[1, 2], [3]])
r.dirichlet([[1, 2], [3]])
g.dirichlet(1.5)
g.standard_normal(size=(10, 2), out=np.zeros((20, 2))[::2])
g.standard_normal(out=np.zeros((3, 4), order="F")).shape
g.standard_normal(out=np.zeros((3, 4))[:, ::2])
g.standard_normal(size=3, out=np.zeros(3, ">f8"))
g.standard_normal(size=3, out=np.zeros(3, "f4"))
g.standard_exponential(size=3, out=np.zeros(3), dtype="f4")
g.random(out=[1.0, 2.0])
r.choice(2, (), replace=True).shape
g.choice(2, (), replace=True).shape
r.randint(0, 2, ()).shape
r.randint(0, 2, (), dtype="u1").shape
x = np.array([1, 2, 3, None], "O") ;; r.shuffle(x) ;; x.tolist()
x = np.zeros(4, "O") ;; x[0] = (1, 1) ;; x[2] = None ;; [r.shuffle(x), x.tolist(), g.shuffle(x), x.tolist()]
x = np.array([1, 2, 3, 4]).view(Sub) ;; [r.permutation(x).tolist(), type(r.permutation(x)).__name__, x.tolist()]
x = np.array([1, 2, 3, 4]).view(Sub) ;; [g.permutation(x).tolist(), type(g.permutation(x)).__name__, x.tolist()]
r.permutation(AsArray(5, 6, 7)).tolist()
g.permutation(AsArray(5, 6, 7)).tolist()
g.permuted(AsArray(5, 6, 7)).tolist()
g.standard_normal(size=(2, 3), out=np.zeros((3, 2)))
g.standard_normal(size=6, out=np.zeros((3, 2)))
g.standard_gamma(1.0, size=(2, 3), out=np.zeros((3, 2)))
g.standard_gamma([1.0, 2.0], out=np.zeros((3, 2)))[0, 0] > 0
g.standard_gamma([1.0, 2.0, 3.0], out=np.zeros((3, 2)))
s = Seeds() ;; Generator(PCG64(s)).spawn(2)
s = Seeds() ;; PCG64(s).spawn(2)
s = Seeds() ;; PCG64(s).random_raw(3).tolist()
s = Seeds() ;; MT19937(s).random_raw(3).tolist()

# late: needs W-index
r.choice([], size=(0,)).shape
r.choice(["a", "b"], size=(3, 0, 4)).shape

# late: needs Y4
g.shuffle(np.array(range(5), "i4"))
g.normal(range(3)).tolist()
r.gamma(range(1, 4)).tolist()
g.choice(range(3), p=[0, 1, 0])
g.integers(range(1, 4)).tolist()
""")
def test_unusual_objects(line, late):
    """Objects whose conversion fails, classes derived from arrays, and what only looks like a list."""
    check(line, late)


def test_old_pickles():
    """Pickles that older versions of NumPy have written."""
    import gzip
    import pathlib
    import pickle

    import conftest

    where = pathlib.Path(conftest.real("np.random.__path__")[0]) / "tests/data"
    for name in ("generator_pcg64_np121", "generator_pcg64_np126", "sfc64_np126"):
        if name.startswith("sfc64") and not hasattr(conftest.np().dtype, "__setstate__"):
            pytest.skip("late: needs Y2")
        file = where / f"{name}.pkl.gz"
        with gzip.open(file) as opened:
            got = pickle.load(opened)
        state = getattr(got, "bit_generator", got).state
        want = conftest.real(
            f"(lambda g: repr(getattr(g, 'bit_generator', g).state))"
            f"(__import__('pickle').load(__import__('gzip').open({str(file)!r})))"
        )
        if "array" not in want:
            assert repr(state) == want
        else:
            words = conftest.real(f"__import__('pickle').load(__import__('gzip').open({str(file)!r})).state['state']['state'].tolist()")
            assert state["state"]["state"].tolist() == words


@lines("""
g.multinomial(AsArray(20.0, 10.0), [0.5, 0.5])
g.multinomial(5, AsArray('0.5', '0.5'))
g.hypergeometric(AsArray(5.0, 9.0), 3, 4)
g.binomial(AsArray(5.0), 0.5)
g.normal(AsArray(5, 9), 2.0)
r.dirichlet(AsArray(1))
g.beta(1.0, type('A', (), {'__array__': lambda self, dtype=None: [1.0]})())
g.beta(1.0, type('A', (), {'__array__': lambda self: np.array(1.0)})())
r.beta(1.0, type('A', (), {'__array__': lambda self, dtype: np.array([2], 'i4')})())
""")
def test_objects_with_array_method(line, late):
    """`__array__` is asked for the type that the function needs."""
    check(line, late)
