"""Pickles and copies. Every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
np.arange(3).__reduce_ex__('a')
np.arange(3).__reduce_ex__()
np.arange(3).__reduce__(1)
np.array([1,2]).__deepcopy__()
np.arange(3).__reduce__()[1:]
np.arange(6).reshape(2,3).T.__reduce__()[2]
np.array([1,None]).__reduce__()[2]
np.arange(24).reshape(2,3,4)[::-1].__reduce_ex__(5)[1:]
import pickle;; pickle.loads(pickle.dumps(np.arange(3),2))
import pickle;; [pickle.loads(pickle.dumps(np.zeros(3,[('x',d,0)])['x'],p)).dtype for d in ('S','U','V') for p in (2,3,4,5)]
import pickle;; s=np.array([(1,2.5)],'i4,f8')[0];; r=pickle.loads(pickle.dumps(s));; r, r.flags.owndata, s.flags.owndata, np.asarray(r).base, np.asarray(s).base is s, np.array(r,'f4,f4')
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('i4'),False,b'abcdefgh'));; a
a=np.zeros(3);; a.__setstate__(((2,),np.dtype('i4'),False,b'abcdefgh'));; a
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('i4'),False,b'abcdefg'));; a
a=np.zeros(3);; a.__setstate__((3,(2,),np.dtype('i4'),False,b'abcdefg'));; a
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('i4'),False,5));; a
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('O'),False,5));; a
a=np.zeros(3);; a.__setstate__((1,(-2,),np.dtype('i4'),False,b''));; a
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('>i4'),False,'abcdefg\xff'));; a
a=np.zeros(3);; a.__setstate__((1,(2,2),np.dtype('i2'),True,b'abcdefgh'));; a
a=np.zeros(3);; a.__setstate__(5);; a
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('S'),False,b''));; (a, a.itemsize)
a=np.zeros(3);; a.__setstate__((1,(2,3),np.dtype('>U'),True,b''));; (a, a.itemsize)
a=np.zeros(3);; a.__setstate__((1,(2,),np.dtype('V'),False,b''));; (a, a.itemsize)
import pickle;; [pickle.loads(pickle.dumps(np.ndarray(3,np.dtype((c,0))),2)).itemsize for c in (bytes,str)]
import copy;; copy.copy(np.arange(6).reshape(2,3).T)
import copy;; a=np.array([[1],None]);; b=copy.deepcopy(a);; b[0].append(2);; (a,b)
import copy;; a=np.zeros(2,[('x','O'),('y','i4')]);; a['x'][0]=[];; b=copy.deepcopy(a);; b['x'][0].append(2);; (a.tolist(),b.tolist())

np.arange(3).dumps()
np.arange(3).__reduce_ex__(5)[1][1:]
np.arange(6).reshape(2,3).T.__reduce_ex__(5)[1][1:]
np.arange(24).reshape(2,3,4).transpose(1,0,2).__reduce_ex__(5)[1][1:]
""")
def test_pickle(line, late):
    same_line(line, late)
