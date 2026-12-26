"""`ndarray.flat`, `flatiter` and `broadcast`: every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
f=np.arange(6).reshape(2,3).flat;; (type(f),len(f),f.index,f.coords,type(f.base))
f=np.arange(6).reshape(2,3).flat;; [next(f) for _ in range(4)];; (f.index,f.coords)
f=np.arange(6).reshape(2,3).flat;; list(f);; (f.index,f.coords)
f=np.arange(6).reshape(2,3).flat;; list(f);; next(f)
f=np.arange(6).reshape(2,3).T.flat;; [x for x in f]
f=np.arange(6).reshape(2,3).flat;; iter(f) is f
f=np.arange(6).reshape(2,3).flat;; f[4]
f=np.arange(6).reshape(2,3).flat;; f[-1]
f=np.arange(6).reshape(2,3).flat;; f[6]
f=np.arange(6).reshape(2,3).flat;; f[-7]
f=np.arange(6).reshape(2,3).flat;; f[1:4]
f=np.arange(6).reshape(2,3).T.flat;; f[1:6:2]
f=np.arange(6).reshape(2,3).flat;; f[::-1]
f=np.arange(6).reshape(2,3).flat;; f[4:1]
f=np.arange(6).reshape(2,3).flat;; f[...]
f=np.arange(6).reshape(2,3).flat;; f[()]
f=np.arange(6).reshape(2,3).flat;; f[None]
f=np.arange(6).reshape(2,3).flat;; f[1,2]
f=np.arange(6).reshape(2,3).flat;; f[(1,)]
f=np.arange(6).reshape(2,3).flat;; f[[1,5,0]]
f=np.arange(6).reshape(2,3).flat;; f[[[1,5],[0,-1]]]
f=np.arange(6).reshape(2,3).flat;; f[[1,6]]
f=np.arange(6).reshape(2,3).flat;; f[[]]
f=np.arange(6).reshape(2,3).flat;; f[[1.]]
f=np.arange(6).reshape(2,3).flat;; f[1.5]
f=np.arange(6).reshape(2,3).flat;; f[np.array([1.])]
f=np.arange(6).reshape(2,3).flat;; f['a']
f=np.arange(6).reshape(2,3).flat;; f[['a']]
f=np.arange(6).reshape(2,3).flat;; f[True]
f=np.arange(6).reshape(2,3).flat;; f[False]
f=np.arange(6).reshape(2,3).flat;; f[np.array(True)]
f=np.arange(6).reshape(2,3).flat;; f[[True]*6]
f=np.arange(6).reshape(2,3).flat;; f[np.array([1,0,1,0,0,1],'?')]
f=np.arange(6).reshape(2,3).flat;; f[np.array([1,0,1],'?')]
f=np.arange(6).reshape(2,3).flat;; f[np.array([1,0,1,0,0,1,1],'?')]
f=np.arange(6).reshape(2,3).flat;; f[np.array([1,0,1,0,0,1,0],'?')]
f=np.arange(6).reshape(2,3).flat;; f[np.zeros((2,3))==0]
f=np.arange(6).reshape(2,3).flat;; f[np.array(3)]
f=np.arange(6).reshape(2,3).flat;; f[np.array([3,1],'u1')]
f=np.arange(6).reshape(2,3).flat;; f[10**30]
f=np.arange(6).reshape(2,3).flat;; next(f);; f[4];; f.index
f=np.arange(6).reshape(2,3).flat;; f.__getitem__(slice(0,2),1)
f=np.array(5).flat;; (list(f),len(f),f.coords)
f=np.array(5).flat;; f[0]
f=np.array(5).flat;; f[:]
f=np.zeros((0,3)).flat;; (list(f),len(f))
f=np.zeros((0,3)).flat;; f[:]
a=np.arange(6).reshape(2,3);; a.flat[1]=9;; a
a=np.arange(6).reshape(2,3);; a.flat[-1]=9;; a
a=np.arange(6).reshape(2,3);; a.flat[6]=9
a=np.arange(6).reshape(2,3);; a.flat[1:4]=9;; a
a=np.arange(6).reshape(2,3);; a.flat[1:4]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[...]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[::2]=[7,8,9,10];; a
a=np.arange(6).reshape(2,3);; a.flat[[0,5]]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[[0,5,5]]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[[0,6]]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[np.array([1,0,1,0,0,1],'?')]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[np.array([1,0,1],'?')]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[True]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[False]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[np.array(True)]=[7,8];; a
a=np.arange(6).reshape(2,3);; a.flat[()]=5;; a
a=np.arange(6).reshape(2,3);; a.flat[1]=[1,2];; a
a=np.arange(6).reshape(2,3);; a.flat[1]=[3];; a
a=np.arange(6).reshape(2,3);; a.flat[1]='x';; a
a=np.arange(6).reshape(2,3);; a.flat[1:3]=[];; a
a=np.arange(6).reshape(2,3);; a.flat[1:3]=[1.5,2.5];; a
a=np.arange(6).reshape(2,3);; a.flat[None]=5
a=np.arange(6).reshape(2,3);; a.flat[1,2]=5
a=np.arange(6).reshape(2,3);; a.flat[1.5]=5
a=np.arange(6).reshape(2,3);; a.flat[np.array(3)]=5;; a
a=np.arange(6).reshape(2,3);; del a.flat[1]
a=np.arange(6).reshape(2,3);; a.flat=[1,2];; a
a=np.arange(6).reshape(2,3);; a.flat=7;; a
a=np.arange(6).reshape(2,3);; a.flat=[];; a
a=np.arange(6).reshape(2,3).T;; a.flat=np.arange(10,16);; a
a=np.arange(6).reshape(2,3);; a.flags.writeable=False;; a.flat[1]=5
a=np.arange(6).reshape(2,3);; a.flags.writeable=False;; a.flat=5
a=np.arange(6).reshape(2,3);; a.flat.__array__()
a=np.arange(6).reshape(2,3);; a.flat.__array__().base is a
a=np.arange(6).reshape(2,3).T;; a.flat.__array__()
a=np.arange(6).reshape(2,3);; a.flat.__array__('f8')
a=np.arange(6).reshape(2,3);; np.array(a.flat)
a=np.arange(6).reshape(2,3);; np.asarray(a.flat)
a=np.arange(6).reshape(2,3).T;; a.flat.copy()
a=np.arange(6).reshape(2,3);; a.flat.copy(1)
a=np.arange(6).reshape(2,3);; a.flat==a.flat
a=np.arange(6).reshape(2,3);; a.flat<3
a=np.arange(6).reshape(2,3);; a.flat!=[0,1,2,3,4,6]
a=np.arange(6).reshape(2,3);; a.flat==None
a=np.arange(6).reshape(2,3);; a.flat.base is a
a=np.arange(6).reshape(2,3);; a.flat.index=3
a=np.arange(6).reshape(2,3);; a.flat.coords=3
a=np.arange(6).reshape(2,3);; a.flat.base=3
a=np.arange(6).reshape(2,3);; hash(a.flat)
a=np.zeros((1,)*33);; a.flat
a=np.zeros((1,)*32);; len(a.flat)
np.flatiter()
np.flatiter(np.arange(3))
np.flatiter.__mro__
class A(np.flatiter): pass
class A(np.ndarray): pass\na=np.arange(4).view(A);; [type(a.flat[1]),type(a.flat[1:3]),type(a.flat[[1,2]]),type(a.flat[...]),type(a.flat.copy()),type(a.flat.__array__())]
a=np.array([None,3,'x'],'O');; list(a.flat)
a=np.array([None,3,'x'],'O');; a.flat[1]=[1,2,3];; a
a=np.array([None,3,'x'],'O');; a.flat[1:]=[4,5];; a
a=np.zeros(2,[('a','i4'),('b','S3')]);; a.flat[0]=(1,b'x');; a
a=np.zeros(2,[('a','i4'),('b','S3')]);; a.flat[0]
a=np.array([1,2,3],'>i4');; (a.flat[1],a.flat[1:],a.flat[[0]])
a=np.array(['ab','c']);; (a.flat[1],a.flat[:])
""")
def test_flat(line, late):
    same_line(line, late)


@lines(r"""
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; (b.shape,b.nd,b.ndim,b.size,b.numiter,b.index)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; list(b)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; list(b);; (b.index,next(b,'end'))
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; next(b);; next(b);; (b.index,[i.index for i in b.iters],[i.coords for i in b.iters])
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; next(b);; b.reset();; (b.index,next(b))
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; b.reset(1)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; [type(i) for i in b.iters],type(b.iters)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; [list(i) for i in b.iters]
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; [i.base.shape for i in b.iters]
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; [len(i) for i in b.iters]
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; [i.__array__() for i in b.iters]
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; iter(b) is b
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; len(b)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; b.size=3
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; b.x=3
np.broadcast(np.arange(3),np.arange(2))
np.broadcast(np.zeros((3,1)),np.zeros((2,3,2)),np.zeros((4,3,2)))
np.broadcast(1,[2,3]).shape
np.broadcast(1,2).shape
b=np.broadcast();; (b.shape,b.nd,b.size,b.numiter,b.iters,b.index)
b=np.broadcast();; next(b)
b=np.broadcast();; list(b)
b=np.broadcast(5);; (b.shape,b.numiter,list(b))
b=np.broadcast(np.zeros((0,3)));; (b.shape,b.size,list(b))
np.broadcast(*[1]*64).numiter
np.broadcast(*[1]*65)
np.broadcast(1,2,x=3)
np.broadcast(x=3)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; c=np.broadcast(b,np.zeros((4,1,1)));; (c.shape,c.numiter)
b=np.broadcast(np.arange(3),np.arange(2)[:,None]);; np.broadcast(b).numiter
b=np.broadcast(*[1]*40);; np.broadcast(b,b)
b=np.broadcast(*[1]*32);; np.broadcast(b,b).numiter
np.broadcast(np.broadcast_to(1,(2**40,1)) if False else 1).shape
np.broadcast({1:2},'ab').shape
np.broadcast(np.zeros((1,)*64)).nd
np.broadcast([[1],[1,2]])
np.broadcast.__mro__,np.broadcast.__name__,np.broadcast.__module__
class A(np.broadcast): pass
class A(np.ndarray): pass\nb=np.broadcast(np.arange(2).view(A));; [type(i.base) for i in b.iters]
a=np.arange(3);; b=np.broadcast(a,1);; b.iters[0][1]=9;; a
""")
def test_broadcast(line, late):
    same_line(line, late)


@lines(r"""
a=np.arange(6);; a.flat[([0,1],True)]
a=np.arange(6);; a.flat[None]
a=np.arange(6);; a.flat[None,1]
a=np.arange(6);; a.flat[[0,1],None]
a=np.arange(6);; a.flat[1,2]=[]
a=np.arange(6);; a.flat[1,2]='a'
a=np.arange(6);; a.flat[1.5:]='a'
a=np.arange(6);; a.flat[1.5:]=1
a=np.arange(6);; a.flat[1.5:]=[]
a=np.arange(6);; a.flat[9]=[];; a
a=np.arange(6);; a.flat[9]='a'
a=np.arange(6);; a.flat[9]=1
a=np.arange(6);; a.flat[[1,9]]=1
a=np.arange(6);; a.flat[[1,2]]=[];; a
f=np.arange(6).flat;; next(f);; f[2:0:0]
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [(...,0)]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [(slice(1,1.5),)]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [slice(1,1.5)]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [slice(None,None,0)]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [(0,1)]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [None]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [9]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
f=np.arange(6).flat;; [next(f),next(f)];;r=[]\nfor i in [[9]]:\n  try: f[i]\n  except Exception as e: r.append(str(e))\n  r.append(f.index)\n;; r
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[...,0]=1\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[[0,1]]=[]\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[[0,1]]="a"\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[1:0:0]=1\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[1:1.5]=1\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[1:1.5]="a"\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[0,1]=1\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
a=np.arange(6);; f=a.flat;; [next(f),next(f)];;r=[]\ntry: f[9]=1\nexcept Exception as e: r.append(str(e))\n;; (r,f.index,a)
""")
def test_wrong_flat_indices(line, late):
    same_line(line, late)
