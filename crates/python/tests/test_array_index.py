"""Indexing, iteration and the other operations of sequences. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.arange(6).flags[5]
a=np.arange(3);; a[1:].data=bytearray(24)
a=np.zeros((),'O');; a[()]=a;; bool(a)
a=np.zeros((),'O');; a[()]=a;; int(a)
a=np.zeros((),'O');; a[()]=a;; float(a)
np.array(5).__iter__()
np.array([1,2]).__setitem__(0)
np.array([1,2]).__getitem__()
np.array([1,2]).__delitem__(0)
np.concat if False else np.arange(3).__len__()
match_result=None;; \nmatch np.arange(3):\n  case [a,b,c]: match_result=(a,b,c);; match_result
a,b=np.arange(2);; (a,b)
[*np.arange(3)]
reversed(np.arange(3))
list(reversed(np.arange(3)))
np.arange(12)[3]
np.arange(12)[-3]
np.arange(12)[12]
np.arange(12)[-13]
np.arange(12)[2:8:2]
np.arange(12)[::-1]
np.arange(12)[...]
np.arange(12)[None]
np.arange(12)[()]
np.arange(12).reshape(3,4)[1]
np.arange(12).reshape(3,4)[1,2]
np.arange(12).reshape(3,4)[1,2,3]
np.arange(12).reshape(3,4)[:,2]
np.arange(12).reshape(3,4)[...,2]
np.arange(12).reshape(3,4)[1.0]
np.arange(12).reshape(3,4)[...,...]
np.arange(12).reshape(3,4)[5,0]
np.arange(12).reshape(3,4)[0,5]
np.arange(12).reshape(3,4)[-4]
np.arange(12).reshape(3,4)[None,1,...,None]
np.array(5)[()]
np.array(5)[...]
np.array(5)[0]
np.array(5)[None]
len(np.arange(12).reshape(3,4))
len(np.array(1))
list(np.arange(4))
[list(i) for i in np.arange(4).reshape(2,2)]
iter(np.array(4))
a=np.arange(4);; a[1]=7;; a
a=np.arange(4);; a[1:]=7;; a
a=np.arange(4);; a[...]=[4,3,2,1];; a
a=np.arange(4);; a[1:]=[1,2];; a
a=np.arange(4.);; a[2]='x';; a
a=np.arange(4.);; a[2]='1.5';; a
a=np.arange(4);; del a[1];; a
a=np.arange(4);; a[9]=1;; a
a=np.arange(4);; a[1]=[1,2];; a
a=np.arange(4);; a[1]=[1];; a
a=np.array([None,1,[2]]);; a[0]=[1,2];; a
a=np.zeros((2,2),'O');; a[0]=[[1],2];; a
a=np.zeros(3,[('a','i4'),('b','S3')]);; a['a']=[1,2,3];; a[1]=(5,b'xyz');; a
a=np.zeros(3,[('a','i4'),('b','S3')]);; a['c']
a=np.zeros(3,[('a','i4'),('b','S3')]);; a[1]['a']
np.arange(3)+[1,2,3]
np.arange(4)==[1,2]
np.arange(4)==[1,[2]]
np.arange(6)[np.array(3)]
np.arange(6)[np.array(3):5]
np.arange(6).reshape(2,3)[np.array(1)]
np.arange(6).reshape(2,3)[np.array(1),0]
np.arange(6).reshape(2,3)[np.array(1),np.array(0)]
np.arange(6)[np.array(2.)]
np.arange(6)[[1.]]
np.arange(6)[[[1],[1,2]]]
np.arange(6)[(slice(None),)*70]
np.arange(6)[(slice(None),)*170]
np.arange(6)[10**30]
np.arange(6)[1:10**30]
np.arange(6)[1:3.0]
np.arange(6)[::0]
np.arange(6)[object()]
class T(tuple): pass;; np.arange(6).reshape(2,3)[T((1,2))]
class I:\n  def __index__(self): return 2;; np.arange(6)[I()]
class I:\n  def __index__(self): raise ValueError('no');; np.arange(6)[I()]
a=np.arange(6).reshape(2,3);; a[1,1]=9;; a[0]=[7,8,9];; a
a=np.arange(6).reshape(2,3);; a[:,1]=9;; a
a=np.arange(6).reshape(2,3);; a[:,1]=[1,2,3];; a
a=np.arange(6).reshape(2,3);; a[...]=a.T;; a
a=np.arange(6);; a[1:]=a[:-1];; a
a=np.arange(6);; a[np.array(3)]=9;; a
a=np.zeros((2,2),'O');; a[0,0]=[1,2];; a[1]=[[1],[2]];; a
a=np.zeros((2,2),'O');; a[0]=[1,2,3];; a
a=np.zeros(2,'S2');; a[0]='abc';; a[1]=5;; a
a=np.zeros(2,'U2');; a[0]='abc';; a[1]=5;; a
a=np.zeros(2,'S2');; a[0]='\xff';; a
a=np.zeros(2,'i1');; a[0]=300;; a
a=np.zeros(2,'u1');; a[0]=-1;; a
a=np.zeros(2,'i1');; a[:]=300;; a
a=np.zeros(2,'i1');; a[0]=np.array(300);; a
a=np.zeros(2,'i4');; a[0]=1.7;; a
a=np.zeros(2,'i4');; a[0]=1j;; a
a=np.zeros(2,'f4');; a[0]=1e60;; a
a=np.arange(6).reshape(2,3);; a[7,[0]]='abc'
a=np.arange(6).reshape(2,3);; a[[True,False,True]]
a=np.arange(6).reshape(2,3);; a[[True,False,True]]='abc'
a=np.arange(6).reshape(2,3);; a[...,[True,False]]
a=np.arange(6).reshape(2,3);; a[:,0,[1]]='abc'
a=np.array(3,'u1');; a[np.array(True),:1]=-1
a=np.arange(6).reshape(2,3);; a[...,...,'a']
a=np.arange(6).reshape(2,3);; a[(None,)*63]
a=np.arange(6).reshape(2,3);; a[(None,)*62].shape
a=np.arange(6).reshape(2,3);; a[(None,)*63+([0],)]
a=np.arange(6).reshape(2,3);; a[(None,)*62+([[0]],)]
class S(np.ndarray): __getitem__=lambda s,i:1/0;; a=np.arange(3).view(S);; a[1:,2]=5

np.array([1,2]).__contains__(1)
np.array(5).__contains__(5)
2 in np.arange(4)
7 in np.arange(4)

a=np.arange(5);; [a[i] for i in (0, -1, 4, -5, np.int8(2))], list(a), list(a[::-2]), a[::-2][-1]
np.arange(5)[5]
np.arange(5)[-6]
np.arange(5)[2**62]
np.arange(5)[2**70]
list(np.arange(3,dtype='>i4')), list(np.array([True,False])), list(np.array([1.5,2],'e')), np.arange(3,dtype='>f8')[1]
class C(np.ndarray):\n  def __getitem__(self,i): return 'c',i;; c=np.arange(3).view(C);; c[1], next(iter(c))
class B(np.ndarray): pass;; [type(x).__name__ for x in np.zeros((2,2)).view(B)], np.arange(3).view(B)[1]

a=np.zeros(2,'M8[D]');; a[0]='2020-01-01';; a
a=np.zeros(3,'m8');; a[[0,2]]=np.array([1,2],'m8[D]')
a=np.zeros(3,'m8');; a[[0,2]]=np.array([1,2],'M8[D]')
a=np.zeros(3,'m8');; a[[0,2]]=np.array([1],'m8[D]')[0]
a=np.zeros(3,'m8');; a[np.array([True,False,True])]=np.array([1,2],'M8[D]');; a.view('i8')
a=np.zeros(3,'M8[s]');; a[[0,7]]=np.array(['x','y'])
a=np.zeros(3,'i8');; a[[0,7]]=np.array(['x','y'])
a=np.zeros(3,'i8');; a[[0,1]]=np.array(['x','y'])

dict(np.arange(4).reshape(2,2))

np.arange(5)[True]
a=np.zeros(3,[('a','i4'),('b','S3')]);; a[['a']]
a=np.zeros(3,[('a','i4'),('b','S3')]);; a[['b','a']]
a=np.zeros(3,[('a','i4'),('b','S3')]);; a[['a','a']]
a=np.zeros(3,[('a','i4'),('b','S3')]);; a[['a','z']]
a=np.zeros(3,[('a','i4'),('b','S3')]);; a[[]]
np.arange(6)[[1,2]]
np.arange(6)[[True]*3+[False]*3]
np.arange(6)[True]
np.arange(6)[[]]
np.arange(6)[[[]]]
a=np.arange(6).reshape(2,3);; a[[1]]=9;; a

'a' in np.arange(4)
""")
def test_index(line, late):
    same_line(line, late)
