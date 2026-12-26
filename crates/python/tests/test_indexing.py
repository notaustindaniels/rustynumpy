"""Fancy indexing of arrays, fields and subclasses: every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.arange(6)[[1,2]]
np.arange(6)[[]]
np.arange(6)[[True]*6]
np.arange(6)[[True]*5]
np.arange(6)[np.array([1,2],'u1')]
np.arange(6)[[[1,2],[3,-1]]]
np.arange(6)[[6]]
np.arange(6)[[-7]]
np.arange(6)[[1,2],]
np.arange(6)[(1,2),]
np.arange(6)[True]
np.arange(6)[False]
np.arange(6)[None,[1,2]]
np.arange(6)[['a']]
np.arange(6)['a']
np.arange(6)[1.5]
np.arange(6)[b'a']
np.arange(6)[{}]
np.arange(6)[[1.5]]
np.arange(6)[np.array([1.5])]
np.arange(6)[np.array([])]
np.arange(6)[object()]
np.arange(6)[range(2)]
np.arange(12).reshape(3,4)[[0,2],[1,3]]
np.arange(12).reshape(3,4)[[0,2]]
np.arange(12).reshape(3,4)[:,[1,3]]
np.arange(12).reshape(3,4)[:,[1,3]].strides
np.arange(12).reshape(3,4)[[0,2],1:3]
np.arange(12).reshape(3,4)[[0,2],...]
np.arange(12).reshape(3,4)[[0,2],None]
np.arange(12).reshape(3,4)[[[0],[2]],[1,3]]
np.arange(12).reshape(3,4)[[0,2],[1,2,3]]
np.arange(12).reshape(3,4)[[0,3],[1,2]]
np.arange(12).reshape(3,4)[[0,2],[1,2],[1,2]]
np.arange(12).reshape(3,4)[np.arange(12).reshape(3,4)%2==0]
np.arange(12).reshape(3,4)[np.zeros((3,3))==0]
np.arange(12).reshape(3,4)[np.zeros((3,4,1))==0]
np.arange(12).reshape(3,4)[np.array([True,False,True])]
np.arange(12).reshape(3,4)[np.array([True,False,True]),1]
np.arange(12).reshape(3,4)[:,np.array([True,False,True])]
np.arange(12).reshape(3,4)[np.array([True,False,True]),[1,2]]
np.arange(12).reshape(3,4)[True,...]
np.arange(12).reshape(3,4)[True,[0,1]]
np.arange(12).reshape(3,4)[np.array(1),[1,2]]
np.arange(12).reshape(3,4)[np.array([[1,0]],order='F')].flags.f_contiguous
np.arange(24).reshape(2,3,4)[:,[0,1],[1,2]]
np.arange(24).reshape(2,3,4)[[0,1],:,[1,2]]
np.arange(24).reshape(2,3,4)[0,:,[1,2]]
np.arange(24).reshape(2,3,4)[...,[1,2]].strides
np.arange(24).reshape(2,3,4)[[1,0]].strides
np.array(5)[[]]
np.array(5)[[0]]
np.array(5)[True]
np.array(5)[False]
np.array(5)[np.array(True)]
np.array(5)[True,True]
np.array(5)[None,True]
np.zeros((0,3))[[]]
np.zeros((0,3))[[0]]
np.zeros((3,0))[[0]]
np.zeros((3,0))[[5]]
np.zeros((3,0))[[0],[0]]
np.zeros((1,)*64)[None]
np.zeros((1,)*64)[(None,)*3]
np.zeros((1,)*63)[[[[0]]]]
np.arange(6)[(0,)*200]
np.arange(6)[np.zeros((1,)*40)==0]
np.zeros((2,2),'O')[[0]]
np.array(['ab','c'])[[1,0]]
np.array([1,2,3],'>i4')[[1,0]]
np.array([1,2],'M8[s]')[[1,0]]
np.arange(5)[::2][[1,2]]
np.arange(5)[::-1][[1,2]]
class I:\n  def __index__(self): return 2;; np.arange(5)[I()]
class I:\n  def __index__(self): return 2;; np.arange(5)[I():]
class I:\n  def __index__(self): return 2;; np.arange(5)[[I(),I()]]
class I:\n  def __index__(self): raise KeyError('x');; np.arange(5)[I()]
class I:\n  def __index__(self): raise KeyError('x');; np.arange(5)[I():]
class S:\n  def __len__(self): return 2\n  def __getitem__(self,i): return [1,2][i];; np.arange(5)[S()]
class S:\n  def __array__(self,dtype=None,copy=None): return np.array([1,2]);; np.arange(5)[S()]
class S:\n  def __array__(self,dtype=None,copy=None): return np.array(1);; np.arange(5)[S()]
class S:\n  def __len__(self): raise KeyError('a')\n  def __getitem__(self,i): return [1,2][i];; np.arange(5)[S()]
class T(tuple):\n  def __iter__(self): return iter((1,2));; np.arange(12).reshape(3,4)[T((0,0))]
np.arange(5)[1:'a']
np.arange(5)[::0]
np.arange(5)[1.5:]
""")
def test_get(line, late):
    same_line(line, late)


@lines(r"""
a=np.arange(6);; a[[1,2]]=9;; a
a=np.arange(6);; a[[1,2]]=[7,8];; a
a=np.arange(6);; a[[1,1]]=[7,8];; a
a=np.arange(6);; a[[1,2]]=[7,8,9];; a
a=np.arange(6);; a[[1,9]]=[7,8];; a
a=np.arange(6);; a[[1,2]]=[1.5,2.5];; a
a=np.arange(6);; a[[1,2]]=['1','2'];; a
a=np.arange(6);; a[[1,2]]=['1','x'];; a
a=np.arange(6);; a[[1,2]]=[[7,8]];; a
a=np.arange(6);; a[a>2]=0;; a
a=np.arange(6);; a[a>2]=[7,8,9];; a
a=np.arange(6);; a[a>2]=[7,8];; a
a=np.arange(6);; a[a>2]=[[7],[8]];; a
a=np.arange(6);; a[a>9]=[];; a
a=np.arange(6);; a[[True]*5]=1;; a
a=np.arange(6);; a[True]=1;; a
a=np.arange(6);; a[False]=1;; a
a=np.arange(6);; a[[]]=1;; a
a=np.arange(6);; a[['a']]=1;; a
a=np.arange(6);; a[1.5]=1;; a
a=np.arange(6);; a.flags.writeable=False;; a[[1]]=1
a=np.arange(6);; a[[1,2]]=a[:2];; a
a=np.arange(6);; a[1:]=a[:-1];; a
a=np.arange(6);; a[a[::-1]]=a;; a
a=np.arange(6);; a[a]=a[::-1];; a
a=np.arange(6);; a[np.array(3)]=1;; a
a=np.arange(6);; a[np.array(3),]=1;; a
a=np.arange(12).reshape(3,4);; a[[0,2]]=9;; a
a=np.arange(12).reshape(3,4);; a[[0,2]]=[1,2,3,4];; a
a=np.arange(12).reshape(3,4);; a[[0,2]]=[1,2,3];; a
a=np.arange(12).reshape(3,4);; a[:,[0,2]]=[[1],[2],[3]];; a
a=np.arange(12).reshape(3,4);; a[[0,2],[1,3]]=[5,6];; a
a=np.arange(12).reshape(3,4);; a[[0,2],1:3]=[5,6];; a
a=np.arange(12).reshape(3,4);; a[a%3==0]=-1;; a
a=np.arange(12).reshape(3,4);; a[[True,False,True]]=-1;; a
a=np.arange(12).reshape(3,4);; a[[True,False,True],1]=-1;; a
a=np.arange(12).reshape(3,4);; a[np.array(1),[1,2]]=-1;; a
a=np.arange(12).reshape(3,4);; a[np.array(1),0]=-1;; a
a=np.arange(12).reshape(3,4);; a[np.array(1)]=-1;; a
a=np.arange(12).reshape(3,4);; a[...,None]=-1;; a
a=np.arange(12).reshape(3,4);; a[0,None]=[[1,2,3,4]];; a
a=np.array(5);; a[()]=3;; a
a=np.array(5);; a[...]=3;; a
a=np.array(5);; a[True]=3;; a
a=np.array(5);; a[False]=3;; a
a=np.array(5);; a[0]=3;; a
a=np.array(5);; a[None]=3;; a
a=np.zeros(3,'O');; a[[0,1]]=[[1,2],[3,4]];; a
a=np.zeros(3,'O');; a[[0,1]]=[[1,2],3];; a
a=np.zeros(3,'O');; a[[0,1]]=5;; a
a=np.zeros(3,'O');; a[[0,1]]='ab';; a
a=np.zeros(3,'O');; a[a==0]=[1,2,3];; a
a=np.zeros((2,2),'O');; a[[0]]=[[1,[2]]];; a
a=np.zeros((2,2),'O');; a[0]=[1,[2]];; a
a=np.zeros(3,'S2');; a[[0,1]]=[b'abc',b'd'];; a
a=np.arange(3);; del a[[0]]
""")
def test_set(line, late):
    same_line(line, late)


@lines(r"""
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[['a','c']].dtype
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[['a','c']].base is a
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a['a'].base is a
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a['x']
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[['a','x']]
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[['a','a']]
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[['a',1]]
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[('a','b')]
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[['a']].dtype
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[[]].dtype
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[b'a']
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a['a',1]
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a['a']=[1,2,3];; a[['a','c']]=(5,'x');; a
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a['x']=1
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[1]=(1,2,'z');; a[[1,0]]
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[1]=(1,2)
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[1]=5;; a
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[[0,1]]=(1,2,'z');; a
a=np.zeros(3,[('a','i4'),('b','f8'),('c','S2')]);; a[a['a']==0]=(1,2,'z');; a
a=np.zeros(3,[(('title','a'),'i4'),('b','f8')]);; a['title']
a=np.zeros(3,[('a','i4',(2,)),('b','f8')]);; a['a'].shape
a=np.zeros((),[('a','i4'),('b','f8')]);; (a['a'],a['a'].shape)
np.arange(3)[['a']]
np.arange(3)['a']
""")
def test_fields(line, late):
    same_line(line, late)


CLASS = r"class A(np.ndarray):\n  def __array_finalize__(self,o): log.append(type(o).__name__)\nlog=[];; a=np.arange(6).view(A);; log.clear();; "


@lines(r"""
(type(a[1:3]),log)
(type(a[1]),log)
(type(a[...]),log)
(type(a[[1,2]]),log)
(type(a[a>2]),log)
(type(a[np.array(2)]),log)
(type(a[None]),log)
(type(a[np.array(2):]),log)
(a[[1,2]].base is None,type(a[[1,2]].base))
(type(a.reshape(2,3)[0]),log)
(type(a.reshape(2,3)[:,[1,2]]),log)
a[1:3]=5;; (a.tolist(),log)
a[1]=5;; (a.tolist(),log)
a[[1,2]]=5;; (a.tolist(),log)
a[...]=5;; (a.tolist(),log)
b=a.reshape(2,3);; log.clear();; b[0]=5;; (b.tolist(),log)
b=a.reshape(2,3);; log.clear();; b[0,1]=5;; (b.tolist(),log)
""")
def test_subclass(line, late):
    same_line(CLASS + line, late)


@lines(r"""
class A(np.ndarray):\n  def __getitem__(self,i): return 5\na=np.arange(6).view(A);; a[1:3]=1
class A(np.ndarray):\n  def __getitem__(self,i): return super().__getitem__(i)\na=np.arange(6).view(A);; a[1:3]=1;; a.tolist()
class A(np.ndarray):\n  def __getitem__(self,i): return 5\na=np.arange(6).view(A);; a[1]=1;; a.tolist()
class A(np.ndarray):\n  def __getitem__(self,i): return 5\na=np.arange(6).view(A);; a[[1]]=1;; a.tolist()
class A(np.ndarray):\n  def __getitem__(self,i): return 5\na=np.arange(6).view(A);; a[...]=1;; a.tolist()
class A(np.ndarray):\n  def __setitem__(self,i,v): super().__setitem__(i,v+1)\na=np.arange(6).view(A);; a[1:3]=1;; a.tolist()
""")
def test_overrides(line, late):
    same_line(line, late)


@lines(r"""
a=np.zeros((3,3,3));; a[0.0:,0.0]
a=np.zeros((3,3,3));; a[9,0.0:]
a=np.zeros((3,3,3));; a[0.0:,9]
a=np.zeros((3,3,3));; a[0.0:]
a=np.zeros((3,3,3));; a[0,0,0,0.0:]
a=np.zeros((3,3,3));; a[...,0.0:,9]
a=np.zeros((3,3,3));; a[...,9,0.0:]
a=np.zeros((3,3,3));; a[[9],0.0:]
a=np.zeros((3,3,3));; a[[9],0.0:]=3
a=np.zeros((3,3,3));; a[[True],0.0:]=3
a=np.zeros((3,3,3));; a.flat[0.0:]
a=np.zeros((3,3,3));; a.flat[0.0:,1]
a=np.zeros((3,3,3));; a.flat[0.0:,...]
a=np.zeros((3,3,3));; a.flat[0.0:]=1
""")
def test_order_of_errors(line, late):
    same_line(line, late)


@lines(r"""
b=np.arange(40,dtype='i2');; o=np.ndarray((3,5),'i2',b,0,(1,2));; o[...]=np.arange(15).reshape(3,5);; b
b=np.arange(40,dtype='i2');; o=np.ndarray((3,5),'i2',b,20,(1,-2));; o[...]=np.arange(15).reshape(3,5);; b
b=np.arange(40,dtype='i2');; o=np.ndarray((3,5),'i2',b,20,(-6,-2));; o[...]=np.arange(15).reshape(3,5);; b
b=np.arange(40,dtype='i2');; o=np.ndarray((3,5),'i2',b,20,(2,-2));; mu.copyto(o,np.arange(15).reshape(3,5),where=np.arange(15).reshape(3,5)%2==1);; b
b=np.arange(40,dtype='i2');; o=np.ndarray((3,5),'i2',b,20,(2,2));; o[...]=np.arange(15.).reshape(5,3).T;; b
b=np.arange(4,dtype='i2');; o=np.ndarray((3,5),'i2',b,0,(0,0));; o[...]=np.arange(15.).reshape(3,5);; b
b=np.arange(4,dtype='i2');; o=np.ndarray((3,2),'i2',b,0,(0,2));; o[...]=np.arange(6.).reshape(3,2);; b
""")
def test_targets_that_overlap_with_themselves(line, late):
    """The value that is written last stays."""
    same_line(line, late)


@lines(r"""
a=np.arange(6.);; r=a[[1]];; (r.flags.num,r.base)
a=np.arange(6.).reshape(2,3);; r=a[:,[1]];; (r.flags.num,r.base)
a=np.arange(6.).reshape(2,3);; r=a[1,[1]];; (r.flags.num,r.base)
a=np.arange(6.).reshape(2,3);; r=a[[1]];; (r.flags.num,r.base)
a=np.arange(24.).reshape(2,3,4);; r=a[:,[1,2]];; (r.flags.num,r.strides,r.base)
a=np.arange(6.);; r=a[a>2];; (r.flags.num,r.base)
a=np.arange(6.);; r=a[True];; (r.flags.num,r.base)
a=np.array(5);; r=a[True];; (r.flags.num,r.base)
a=np.arange(6.);; r=a[[[1]]];; (r.flags.num,r.base)
class A(np.ndarray): pass\na=np.arange(6.).view(A);; r=a[[1]];; (r.flags.num,type(r).__name__,type(r.base).__name__)
class A(np.ndarray): pass\na=np.arange(6.).reshape(2,3).view(A);; r=a[:,[1]];; (r.flags.num,type(r).__name__,type(r.base).__name__)
class A(np.ndarray): pass\na=np.arange(6.).view(A);; r=a[a>2];; (r.flags.num,type(r).__name__,type(r.base).__name__)
a=np.arange(3);; a[[5]]=[1,2]
a=np.arange(3);; a[[0,1]]=[1,2,3]
a=np.arange(3);; a[[0,5]]=[1,2,3]
a=np.arange(3,dtype='O');; a[[0,5]]=[1,2,3]
a=np.arange(3,dtype='O');; a[[0,1]]=[1,2,3]
a=np.arange(3,dtype='O');; a[[0,1]]=[[1],[2,3]];; a
a=np.arange(3.);; a[[5]]=np.array([1j])
a=np.arange(3.);; a[[1]]=np.array([1j]);; a
a=np.zeros(3,'V3');; a[[0,1]]=np.arange(3)
a=np.zeros(3,'V3');; a[[0,5]]=np.arange(2)
""")
def test_results_and_order_of_checks(line, late):
    same_line(line, late)
