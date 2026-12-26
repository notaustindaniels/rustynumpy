"""Operators, comparisons, conversions to Python numbers and the methods that calculate. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.array(['ab','c'],'>U3').tolist()
np.array([1,2],'>i4').tolist()
a=np.arange(6);; a.setfield(np.arange(6)+7,'i4');; a
np.arange(6).reshape(2**40,2**40)
np.arange(6).reshape((1,)*65)
np.arange(1).reshape((1,)*64).ndim
np.arange(6).flags==np.arange(3).flags
np.arange(6).flags==np.arange(6).reshape(2,3).flags
np.arange(6).flags!=5
np.arange(6).flags<np.arange(6).flags
hash(np.arange(6).flags)
a=np.arange(6);; a.resize(2**62,2);; a
a=np.arange(3);; a.flags._warn_on_write=True;; a+=1;; a
a=np.arange(3);; a.flags._warn_on_write=True;; a.ctypes.data > 0
class W:\n  __array_priority__=5\n  def __array__(self,dtype=None,copy=None): return np.arange(3)\n  def __array_wrap__(self, arr, context=None, return_scalar=False): return ('w', return_scalar);; np.arange(3)+W()
np.arange(3).__array_wrap__(np.arange(4),None,True)
np.arange(3).__array_wrap__(np.array(4),None,True)
np.arange(3).__array_wrap__(np.array(4),None,False)
np.arange(3).__array_wrap__(np.array(4),None)
np.arange(3).__array_wrap__()
np.arange(3).__array_wrap__(np.array(4),5)
np.arange(3).__array_wrap__(np.array(4),None,False,1)
a=np.arange(6);; (a.squeeze() is a, a.T is a, a.real is a, a.conj() is a, a.astype(a.dtype,copy=False) is a, a.view() is a, a.ravel() is a, a.reshape(6) is a, a.to_device('cpu') is a, a.byteswap(True) is a, a.byteswap() is a, a.__array__() is a, a[...] is a)
a=np.arange(3,dtype='>i4');; a.ctypes.shape
np.ndarray((2**62,4),'i8')
np.ndarray((2**40,),'i8',b'')
np.ndarray((1,)*65)
np.array([1,2]).__lt__('a')
np.array([1,2]).__bool__()
np.array([1,2]).__float__()
np.array([[1]]).__float__()
np.array('1.5').__float__()
np.array('x').__float__()
np.array(None).__float__()
np.array(1j).__float__()
np.array(1j).__int__()
np.array(1.5).__complex__()
np.array(None).__complex__()
np.array('1+2j').__complex__()
np.array(1,'M8[s]').__complex__()
np.array([1,2]).__complex__()
np.array(True).__index__()
np.array(5,'u1').__index__()
bool(np.array('a'))
bool(np.array(''))
bool(np.array('0'))
bool(np.array(b'\x00'))
bool(np.zeros((),[('a','i4')]))
bool(np.array(0.0))
bool(np.array(float('nan')))
bool(np.array([[0]]))
np.array(5).__format__('>5')
np.array([5]).__format__('>5')
np.array(5).__format__(5)
np.array(5).__format__()
import operator;; operator.concat(np.arange(3),np.arange(3))
operator=__import__('operator');; operator.index(np.array(3))
range(np.array(3))
[1]*np.array(3)
np.array(3)*[1,2]
round(np.array(3.7))
round(np.array(3.7),1)
divmod(np.array(5),object())
np.array(3).tolist()
np.arange(6,dtype='>i2').reshape(2,3).tobytes('F')
bool(np.array(1))
bool(np.array([1]))
bool(np.array([]))
bool(np.array([1,2]))
bool(np.array(None))
int(np.array(3.7))
int(np.array([3]))
float(np.array(3))
float(np.array([3]))
complex(np.array(3))
complex(np.array([3]))
complex(np.array('3'))
np.array(3).__index__()
np.array(3.).__index__()
np.array([3]).__index__()
[1,2,3][np.array(1)]
memoryview(np.arange(6,dtype='>i4'))
hash(np.arange(3))
np.arange(3).__array_wrap__(np.arange(4))
np.arange(3).__array_wrap__(5)
format(np.arange(3),'x')
format(np.array(3),'05d')
format(np.array(3.25),'.1f')
np.arange(3).conj()
np.array(['a']).conj()
np.arange(3)+1
np.arange(3)+np.arange(3.)
1-np.arange(3)
np.arange(3)*2.5
-np.array([True])
~np.arange(4.)
pow(np.arange(4),2,3)
a=np.arange(4);; a+=1;; a
a=np.arange(4);; a+=1.5;; a
a=np.arange(4);; a/=4;; a
a=np.arange(4);; a.flags.writeable=False;; a+=1;; a
a=np.arange(4);; b=a;; b+=1;; a is b
np.arange(4)+'a'
np.arange(3)+np.arange(4)
np.arange(4)==np.arange(3)
np.arange(4)=='a'
np.arange(4)!='a'
np.array(4)=='a'
np.array(4)!='a'
np.arange(4)<'a'
np.arange(4)=='abcd'
np.array(1)+1
np.zeros(3,'M8[s]')==np.arange(3)
np.zeros(3,[('a','i4')])<np.zeros(3,[('a','i4')])
np.arange(6).argmax(0,None,True)
np.arange(6).round()
np.arange(6).round(out=5)
np.arange(6).round(out=np.zeros(6))
np.arange(3).conj(np.zeros(3,'c16'))
np.arange(3).conj(np.zeros(4,'c16'))
class P:\n  __array_ufunc__=None\n  def __radd__(s,o): return 'radd'\n  def __req__(s,o): return 1\n  def __eq__(s,o): return 'eq'\n  def __lt__(s,o): return 'lt'\n  def __gt__(s,o): return 'gt';; a=np.arange(3);; (a+P(), a==P(), a<P())
class P:\n  __array_ufunc__=None;; a=np.arange(3);; a+P()
class P:\n  __array_priority__=100\n  def __radd__(s,o): return 'radd';; a=np.arange(3);; a+P()
class P:\n  __array_priority__=100\n  def __radd__(s,o): return 'radd';; a=np.arange(3);; a+=P();; a
np.array([1,2]).__array_priority__
np.ndarray.__array_priority__
np.ndarray.__basicsize__ > 0
np.arange(3).ctypes.data > 0
np.array([[1,2],[3,4]],order='F')=='a'
np.array([[1,2],[3,4]],order='F')!='a'
np.arange(6).reshape(2,3).T==np.array(['a','b'])
np.zeros((2,3,4)).swapaxes(0,1)[::-1]!='a'
np.zeros((2,3))==np.array(['a','b'])
np.zeros((3,0,4))!=np.array(['a','b','c'])
np.zeros((3,0,4))==np.array(['a','b','c','d'])
np.zeros(3,'V3')==np.zeros(3,'V4')
np.zeros(3,'V3')==np.zeros(3)
np.zeros(3,'V3')!=np.zeros(3,'i4,i4')

# late: needs F-object
np.array([1,2]).__eq__(None)
np.array([1,2]).__add__(object())
np.array(np.array(1),'O').__int__()
np.arange(4)+None
np.arange(4)+[None]*4
np.array([1,None])+1
np.array([1,None])*2
np.arange(4)==None
np.array([1,None])==1
np.array([1,None])==None
np.array([1j,None]).conj()
class P:\n  __array_priority__=-100\n  def __radd__(s,o): return 'radd';; a=np.arange(3);; a+P()

np.arange(6).cumsum()

np.arange(1,4.)**-1
np.arange(6.).round(2)
(np.arange(3)*1j).conj()
(np.arange(3)*1j).conjugate(np.zeros(3,'c16'))
np.arange(4)//3
np.arange(4)%3
np.arange(4)/0
np.arange(4)/3
divmod(np.arange(4),3)
divmod(7,np.arange(1,4))
-np.arange(4)
+np.arange(4)
abs(-np.arange(4))
a=np.arange(4.);; a+=1;; a-=2;; a*=3;; a/=4;; a
a=np.arange(4);; a//=2;; a%=2;; a<<=2;; a>>=1;; a|=8;; a&=12;; a^=1;; a
np.arange(6).round(-1)
(np.arange(6)/7).round(2)
(np.arange(6)/7).round(decimals=2)
(np.arange(6)*(1+2j)/7).round(1)
a=np.zeros(6);; (np.arange(6)/7).round(1,a);; a
a=np.zeros(5);; (np.arange(6)/7).round(1,a);; a
np.arange(4)**2
a=np.arange(4);; a**=2;; a

np.arange(4)<<1
np.arange(4)>>1
np.arange(4)&1
np.arange(4)|1
np.arange(4)^1
~np.arange(4)
np.arange(4)**2.0
np.arange(4)**0.5
np.arange(4)**-1
np.arange(4)**3
2**np.arange(4)
np.arange(4.)**np.array(2)
a=np.arange(4);; a**=3;; a

np.arange(4)==2
np.arange(4)!=2
np.arange(4)<2
np.arange(4)<=2
np.arange(4)>2
np.arange(4)>=2
np.array(1)==1
np.zeros(3,[('a','i4')])==np.zeros(3,[('a','i4')])
np.zeros(3,[('a','i4')])==5
np.zeros(3,[('a','i4')])!=np.zeros((2,1),[('a','i4')])
np.zeros(3,'V4')==np.zeros(3,'V4')
np.zeros((),'V4')==np.zeros((),'V4')
np.zeros(3,'V4')==np.zeros(3,'V5')
np.zeros(3,[('a','i4')])==np.zeros(3,'V4')
np.zeros(3,[('a','i4')])==np.zeros(3,[('b','i4')])
np.zeros(2,[('a','i4',(2,))])==np.zeros(2,[('a','i4',(2,))])
np.zeros((),[])==np.zeros((),[])
class S(np.ndarray): pass;; np.zeros(3,[('a','i4')]).view(S)==np.zeros(3,[('a','i4')])
class S(np.ndarray): pass;; np.zeros(3,[('a','i4')])==np.zeros(3,[('a','i4')]).view(S)
class S(np.ndarray): pass;; np.zeros(3,'V4').view(S)==np.zeros(3,'V4')

# late: needs W-datetime
bool(np.array('NaT','M8[s]'))

# late: needs F-object
np.array([1,2])@object()

np.arange(4)@np.arange(4)
np.arange(4).reshape(2,2)@np.arange(4).reshape(2,2)
np.arange(4)@5
a=np.arange(4.).reshape(2,2);; a@=np.arange(4.).reshape(2,2);; a
a=np.arange(2.);; a@=np.arange(4.).reshape(2,2);; a
a=np.arange(2.);; a@=np.arange(2.);; a

np.arange(4.)**0.5
np.array(['a','b'])=='a'
'a'*np.array(3)
np.array(3)*'a'
a=np.arange(4.);; a**=0.5;; a

# late: needs a binding of argmax (W-reduce is there, but the extension does not call it)
np.arange(6).argmax()
np.arange(6).argmax(1)

np.arange(6).sum()
np.arange(6).reshape(2,3).sum(axis=0)
np.arange(6).max()
np.arange(6).min()
np.arange(6).all()
np.arange(6).clip(1,3)

np.array([5]).__format__('')

# late: needs normalize_axis_index (Y4 is there, but the extension does not have this function)
np.arange(6).mean()
""")
def test_number(line, late):
    same_line(line, late)
