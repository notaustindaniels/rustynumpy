"""`nditer` and `nested_iters`: every line runs with both libraries."""

from conftest import lines, same_line


@lines(r"""
it=np.nditer(np.arange(3));; [x.tolist() for x in it]
it=np.nditer(np.arange(3));; next(it)
it=np.nditer(np.arange(3));; next(it).flags.writeable
it=np.nditer(np.arange(3));; next(it).base is it
it=np.nditer(np.arange(3));; iter(it) is it
it=np.nditer(np.arange(3));; [next(it).item() for _ in range(3)];; (it.finished, next(it, 'end'))
it=np.nditer(np.arange(6).reshape(2,3));; (it.shape,it.ndim,it.nop,it.itersize,it.iterindex,it.iterrange,it.finished)
it=np.nditer(np.arange(6).reshape(2,3));; it.multi_index
it=np.nditer(np.arange(6).reshape(2,3));; it.index
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; [(it.multi_index,x.item()) for x in it]
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; it.shape
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; it.multi_index=(1,2);; (it.value.item(),it.iterindex)
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; it.multi_index=(1,);; it
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; it.multi_index=5;; it
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; it.multi_index=(1,3);; it
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; it.multi_index=(1,'a');; it
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; del it.multi_index
it=np.nditer(np.arange(6).reshape(2,3));; it.multi_index=(0,0)
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; [x for x in it];; it.multi_index
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; [x for x in it];; it.value
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; [x for x in it];; it[0]
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; [x for x in it];; len(it)
it=np.nditer(np.arange(6).reshape(2,3),['multi_index']);; [x for x in it];; it.iterindex
it=np.nditer(np.arange(6).reshape(2,3),['c_index'],order='F');; [(it.index,x.item()) for x in it]
it=np.nditer(np.arange(6).reshape(2,3),['f_index']);; [(it.index,x.item()) for x in it]
it=np.nditer(np.arange(6).reshape(2,3),['f_index']);; [x for x in it];; it.index
it=np.nditer(np.arange(6).reshape(2,3),['f_index']);; it.index=3;; (it.value.item(),it.iterindex)
it=np.nditer(np.arange(6).reshape(2,3),['f_index']);; it.index=6
it=np.nditer(np.arange(6).reshape(2,3),['f_index']);; it.index='a'
it=np.nditer(np.arange(6).reshape(2,3),['f_index']);; del it.index
it=np.nditer(np.arange(6).reshape(2,3));; it.index=3
it=np.nditer(np.arange(6).reshape(2,3));; it.iterindex=4;; (it.value.item(),it.iterindex,it.finished)
it=np.nditer(np.arange(6).reshape(2,3));; it.iterindex=7
it=np.nditer(np.arange(6).reshape(2,3));; it.iterindex=1.5
it=np.nditer(np.arange(6).reshape(2,3));; del it.iterindex
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; it.iterrange=(1,4);; [x.item() for x in it],it.iterrange
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; it.iterrange=(2,2);; (it.finished,[x.item() for x in it])
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; it.iterrange=(4,2)
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; it.iterrange=(0,9)
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; it.iterrange=3
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; it.iterrange=(3,)
it=np.nditer(np.arange(6).reshape(2,3));; it.iterrange=(1,3)
it=np.nditer(np.arange(6).reshape(2,3),['ranged']);; del it.iterrange
it=np.nditer(np.arange(6).reshape(2,3),['external_loop']);; [x.tolist() for x in it]
it=np.nditer(np.arange(6).reshape(2,3),['external_loop'],order='F');; [x.tolist() for x in it]
it=np.nditer(np.arange(6).reshape(2,3),['external_loop']);; next(it).strides
it=np.nditer(np.arange(6).reshape(2,3),['external_loop','multi_index'])
it=np.nditer(np.arange(6).reshape(2,3),['external_loop','c_index'])
it=np.nditer(np.arange(6).reshape(2,3)[:,::-1]);; [x.item() for x in it]
it=np.nditer(np.arange(6).reshape(2,3)[::-1],order='C');; [x.item() for x in it]
it=np.nditer(np.arange(6).reshape(2,3).T);; [x.item() for x in it]
it=np.nditer([np.arange(3),np.arange(6).reshape(2,3)]);; [(a.item(),b.item()) for a,b in it]
it=np.nditer((np.arange(3),np.arange(6).reshape(2,3)));; it.value
it=np.nditer([np.arange(3),np.arange(6).reshape(2,3)]);; [type(x) for x in it.operands], it.operands
it=np.nditer([np.arange(3),np.arange(6).reshape(2,3)],['multi_index']);; it.itviews
it=np.nditer([np.arange(3),np.arange(4)])
it=np.nditer([np.arange(3),None]);; [y.__setitem__((),x*2) for x,y in it];; it.operands[1]
it=np.nditer([np.arange(3),None],[],[['readonly'],['writeonly','allocate']]);; it.operands[1].dtype
it=np.nditer([np.arange(3),None],op_dtypes=[None,'f8']);; it.dtypes
it=np.nditer([np.arange(3),None],op_dtypes=['f8']);; it.dtypes
it=np.nditer([np.arange(3),None],op_dtypes='f8');; it.dtypes
it=np.nditer([np.arange(3),None],op_dtypes=['f8','f8'],flags=['buffered']);; it.dtypes
it=np.nditer(np.arange(3),op_dtypes=['f8']);; it.dtypes
it=np.nditer(np.arange(3),op_dtypes=['f8'],flags=['buffered']);; [x.tolist() for x in it]
it=np.nditer(np.arange(3.),op_dtypes=['i8'],flags=['buffered']);; it.dtypes
it=np.nditer(np.arange(3.),op_dtypes=['i8'],flags=['buffered'],casting='same_kind')
it=np.nditer(np.arange(3.),op_dtypes=['i8'],flags=['buffered'],casting='unsafe');; [x.tolist() for x in it]
it=np.nditer(np.arange(3.),op_dtypes=['i8'],op_flags=['readwrite'],flags=['buffered'],casting='safe')
it=np.nditer(np.arange(3),op_dtypes=['f8'],op_flags=['readonly','copy']);; [x.tolist() for x in it]
it=np.nditer(None)
it=np.nditer([])
it=np.nditer([None,None])
it=np.nditer([np.arange(2)]*65)
len(np.nditer([np.arange(2)]*64).operands)
np.nditer()
np.nditer(1,2,3,4,5,6,7,8,9,10)
np.nditer(np.arange(2),flags='c_index')
np.nditer(np.arange(2),flags=['nothing'])
np.nditer(np.arange(2),flags=[b'c_index']).index
np.nditer(np.arange(2),flags=[3])
np.nditer(np.arange(2),flags=['\xe9'])
np.nditer(np.arange(2),flags=None).nop
np.nditer(np.arange(2),flags=('c_index',)).index
np.nditer(np.arange(2),flags=['c_index','f_index'])
np.nditer(np.arange(2),flags=['grow_inner','buffered']).nop
np.nditer(np.arange(2),flags=['growinner','buffered']).nop
np.nditer(np.arange(2),flags={'c_index':1})
np.nditer(np.arange(2),op_flags='readonly')
np.nditer(np.arange(2),op_flags=['readonly']).nop
np.nditer(np.arange(2),op_flags=[['readonly']]).nop
np.nditer(np.arange(2),op_flags=['nothing'])
np.nditer(np.arange(2),op_flags=[['nothing']])
np.nditer(np.arange(2),op_flags=['readonly','writeonly'])
np.nditer(np.arange(2),op_flags=[])
np.nditer(np.arange(2),op_flags=[3])
np.nditer(np.arange(2),op_flags=['allocate'])
np.nditer([np.arange(2),np.arange(2)],op_flags=['readonly']).nop
np.nditer([np.arange(2),np.arange(2)],op_flags=[['readonly'],['readwrite']]).nop
np.nditer([np.arange(2),np.arange(2)],op_flags=[['readonly']])
np.nditer([1,2],op_flags=['readwrite'])
np.nditer([[1,2],[3,4]]).nop
np.nditer([1,2]).nop
np.nditer(5).value
np.nditer((5,6)).value
np.nditer([1,[2]],op_flags=[['readonly'],['readwrite','updateifcopy']])
a=np.arange(3);; a.flags.writeable=False;; np.nditer(a,op_flags=['readwrite'])
a=np.arange(3);; it=np.nditer(a,op_flags=['readwrite']);; [x.__setitem__(...,x*2) for x in it];; a
a=np.arange(3);; it=np.nditer(a,op_flags=['readwrite']);; it[0]=9;; it.iternext();; it[0]=8;; a
a=np.arange(3);; it=np.nditer(a);; it[0]=9
a=np.arange(3);; it=np.nditer(a);; it[1]
a=np.arange(3);; it=np.nditer(a);; it[-1]
a=np.arange(3);; it=np.nditer(a);; it[-2]
a=np.arange(3);; it=np.nditer(a);; it['a']
a=np.arange(3);; it=np.nditer(a);; it[1.5]
a=np.arange(3);; it=np.nditer(a);; del it[0]
a=np.arange(3);; it=np.nditer([a,a+1,a+2]);; it[0:2]
a=np.arange(3);; it=np.nditer([a,a+1,a+2]);; it[::2]
a=np.arange(3);; it=np.nditer([a,a+1,a+2]);; it[-2:]
a=np.arange(3);; it=np.nditer([a,a+1,a+2]);; it[5:]
a=np.arange(3);; it=np.nditer([a,a+1,a+2]);; it[...]
a=np.arange(3);; it=np.nditer([a,a+1,a+2]);; len(it)
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it[0:2]=[5,6];; it[:]
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it[0:2]=[5]
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it[0:2]=5
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it[::2]=[5,6]
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it['a']=5
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it[3]=5
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; it[1]=[1,2]
a=np.arange(3);; it=np.nditer([a,a+1,a+2],op_flags=['readwrite']);; del it[0:1]
a=np.arange(3);; it=np.nditer(a);; next(it);; b=it.copy();; (next(it).item(),next(b).item(),next(b).item(),b.iterindex)
a=np.arange(3);; it=np.nditer(a);; import copy;; b=copy.copy(it);; (type(b),[x.item() for x in b])
a=np.arange(3);; it=np.nditer(a);; (it.iternext(),it.iternext(),it.iternext(),it.iternext(),it.finished)
a=np.arange(3);; it=np.nditer(a);; [x for x in it];; it.reset();; [x.item() for x in it]
a=np.arange(3);; it=np.nditer(a);; it.enable_external_loop();; [x.tolist() for x in it]
a=np.arange(3);; it=np.nditer(a,['multi_index']);; it.enable_external_loop()
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index']);; it.remove_axis(1);; [x.item() for x in it]
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index']);; it.remove_axis(1);; it.remove_multi_index();; (it.shape,it.has_multi_index)
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index']);; it.remove_axis(5)
a=np.arange(6).reshape(2,3);; it=np.nditer(a);; it.remove_axis(1)
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index']);; it.remove_axis()
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index']);; it.remove_axis('a')
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index']);; it.remove_multi_index();; it.multi_index
a=np.arange(6).reshape(2,3);; it=np.nditer(a);; it.remove_multi_index()
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['multi_index','c_index']);; (it.has_index,it.has_multi_index,it.has_delayed_bufalloc,it.iterationneedsapi)
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc']);; it.has_delayed_bufalloc
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc']);; it.value
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc']);; it[0]
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc']);; it[0]=1
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc','c_index']);; it.has_delayed_bufalloc, it.has_index
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc','multi_index']);; it.multi_index
a=np.arange(6).reshape(2,3);; it=np.nditer(a,['buffered','delay_bufalloc']);; it.reset();; (it.has_delayed_bufalloc,it.value)
a=np.array([None,1]);; it=np.nditer(a)
a=np.array([None,1]);; it=np.nditer(a,['refs_ok']);; ([x.item() for x in it],it.iterationneedsapi)
a=[np.dtype(d) for d in ('i2,u1','i2','(2,)i4,u1','U2')];; [np.nditer(np.zeros(3,x),['buffered'],[['writeonly']],[y],casting='unsafe').iterationneedsapi for x in a for y in ('i4','f8','S3','m8','V3','i4,i4')]
a=np.zeros(3,[('a','i4')]);; [np.nditer(a,['buffered'],[[f]],[d],casting='unsafe').iterationneedsapi for f in ('readonly','readwrite','writeonly') for d in ('i2','f8','S3')]
a=np.zeros((0,3));; it=np.nditer(a)
a=np.zeros((0,3));; it=np.nditer(a,['zerosize_ok']);; ([x for x in it],it.finished,it.itersize)
a=np.zeros((0,3));; it=np.nditer(a,['zerosize_ok']);; it.value
a=np.zeros((0,3));; it=np.nditer(a,['zerosize_ok']);; next(it)
a=np.arange(12.);; it=np.nditer(a,['external_loop','buffered'],op_dtypes='f4',casting='same_kind',buffersize=5);; [x.tolist() for x in it]
a=np.arange(12.);; it=np.nditer(a,['external_loop','buffered'],buffersize=-1)
a=np.arange(12.);; it=np.nditer(a,['external_loop','buffered'],buffersize='a')
a=np.arange(12.);; it=np.nditer(a,order='Z')
a=np.arange(12.);; it=np.nditer(a,casting='Z')
a=np.arange(12.);; it=np.nditer(a,order=None);; it.nop
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[1,0]],order='C');; [x.item() for x in it]
a=np.arange(6).reshape(2,3);; it=np.nditer([a,None],op_axes=[[0,1],[1,0]]);; it.operands[1].shape
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,-1,1]],flags=['multi_index']);; it.shape
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,None,1]],flags=['multi_index'],itershape=(2,4,3));; it.shape
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,1]],itershape=(2,4,3))
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,0]])
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,5]])
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[0,1])
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=5)
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[None])
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,1],[0,1]])
a=np.arange(6).reshape(2,3);; it=np.nditer([a,a],op_axes=[[0,1],[0]])
a=np.arange(6).reshape(2,3);; it=np.nditer([a,a],op_axes=[[0,1],None]);; it.shape
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0]*65])
a=np.arange(6).reshape(2,3);; it=np.nditer(a,op_axes=[[0,'a']])
a=np.arange(6).reshape(2,3);; it=np.nditer(a,itershape=(4,2,3));; [x.item() for x in it][:8]
a=np.arange(6).reshape(2,3);; it=np.nditer(a,itershape=(4,-1,-1));; it.shape
a=np.arange(6).reshape(2,3);; it=np.nditer(a,itershape=(4,3));; it.shape
a=np.arange(6).reshape(2,3);; it=np.nditer(a,itershape='a')
a=np.arange(6).reshape(2,3);; it=np.nditer([a,None],['reduce_ok'],[['readonly'],['readwrite','allocate']],op_axes=[[0,1],[-1,1]]);; it.operands[1][...]=0;; [y.__iadd__(x) for x,y in it];; it.operands[1]
a=np.arange(6).reshape(2,3);; it=np.nditer([a,None],[],[['readonly'],['readwrite','allocate']],op_axes=[[0,1],[-1,1]])
a=np.arange(3);; it=np.nditer(a);; it.__init__(a)
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.value
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.finished
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.ndim
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.reset()
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.copy()
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.iternext()
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; len(it)
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it[0]
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it[0]=1
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.__enter__()
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.close()
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.multi_index
a=np.arange(3);; it=np.nditer.__new__(np.nditer);; it.operands
a=np.arange(3);; it=np.nditer(a);; it.close();; it.value
a=np.arange(3);; it=np.nditer(a);; it.close();; it.close()
a=np.arange(3);; it=np.nditer(a);; it.close();; it.__enter__()
a=np.arange(3);; it=np.nditer(a);; it.close();; it.operands
a=np.arange(3);; it=np.nditer(a);; it.close();; next(it)
a=np.arange(3);; it=np.nditer(a);; it.__exit__(1)
a=np.arange(3);; it=np.nditer(a);; it.__exit__(None,None,None)
a=np.arange(3);; it=np.nditer(a);; it.x=1
np.nditer.__mro__
np.nditer.__name__, np.nditer.__module__
class A(np.nditer): pass\nit=A(np.arange(3));; ([x.item() for x in it],type(it))
class A(np.nditer): pass\nit=A(np.arange(3));; it.x=5;; (it.x,type(it.copy()))
a=np.array([1,2,3],'>i4');; it=np.nditer(a,['buffered'],[['readwrite','nbo','aligned']]);; [x.__setitem__(...,x+1) for x in it];; it.close();; a
a=np.array([1,2,3],'>i4');; it=np.nditer(a,[],[['readwrite','updateifcopy','nbo','aligned']]);; it.__enter__();; [x.__setitem__(...,x+1) for x in it];; it.__exit__(None,None,None);; a
a=np.array([1,2,3],'>i4');; it=np.nditer(a,[],[['readwrite','updateifcopy','nbo','aligned']]);; it.operands[0].flags.writebackifcopy;; [x.__setitem__(...,x+1) for x in it];; del it;; a
a=np.arange(3);; m=np.array([1,0,1],'?');; it=np.nditer([a,m],['buffered'],[['readwrite','writemasked'],['readonly','arraymask']]);; it.nop
a=np.arange(3);; it=np.nditer([a],['buffered'],[['readwrite','writemasked']])
a=np.arange(3);; it=np.nditer(a,op_flags=['readwrite','no_broadcast']);; it.nop
a=np.arange(3);; it=np.nditer([a,None],op_flags=[['readonly'],['writeonly','allocate','no_subtype']]);; o=it.operands[1];; o.fill(7);; o
a=np.arange(3);; it=np.nditer([a,a[::-1]],['copy_if_overlap'],[['readwrite'],['readonly']]);; it.operands[1].tolist(),it.operands[0] is a
a=np.arange(3);; it=np.nditer([a,a],['copy_if_overlap'],[['readwrite'],['readonly','overlap_assume_elementwise']]);; it.operands[1] is a
a=np.arange(3);; it=np.nditer([a,None],['virtual' if False else 'buffered'],[['readonly'],['readwrite','virtual']],op_dtypes=[None,'i8']);; it.nop
a=np.arange(4);; it=np.nditer([a,np.arange(2.)[:,None]],['common_dtype','buffered']);; it.dtypes
""")
def test_nditer(line, late):
    same_line(line, late)


@lines(r"""
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]]);; [[y.item() for y in j] for x in i]
a=np.arange(4);; i,j=np.nested_iters(a.reshape(2,2),[[1],[0]],op_flags=['readwrite','updateifcopy'],op_dtypes='f8',casting='same_kind');; del j;; del i
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]],flags=['multi_index']);; [(i.multi_index,j.multi_index,y.item()) for x in i for y in j]
a=np.arange(12).reshape(2,3,2);; i,j,k=np.nested_iters(a,[[2],[0],[1]]);; [[[z.item() for z in k] for y in j] for x in i]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]],flags=['external_loop']);; [[y.tolist() for y in j] for x in i]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]],flags=['external_loop','buffered'],op_dtypes='f8');; [[y.tolist() for y in j] for x in i]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters([a,None],[[1],[0,2]],op_flags=[['readonly'],['writeonly','allocate']]);; [[y.__setitem__(...,x) for x,y in j] for _ in i];; j.operands[1].shape
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[1]])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,5)
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[1,2])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[1],[]])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[1],[1]])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[0],[-1]])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[0],[5]])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[0],['a']])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[[0]*65,[1]])
a=np.arange(12).reshape(2,3,2);; np.nested_iters(a,[])
np.nested_iters([],[[0],[1]])
a=np.arange(12).reshape(2,3,2);; len(np.nested_iters(a,[[0],[1],[2]]))
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]]);; i.iterindex=2;; [y.item() for y in j]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]],['c_index']);; i.index=2;; [y.item() for y in j]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]],['multi_index']);; i.multi_index=(2,);; [y.item() for y in j]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]]);; next(i);; next(i);; i.reset();; [y.item() for y in j]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]]);; i.copy()
a=np.zeros((0,3,2));; i,j=np.nested_iters(a,[[1],[0,2]],['zerosize_ok']);; [[y for y in j] for x in i]
a=np.zeros((3,0));; i,j=np.nested_iters(a,[[1],[0]],['zerosize_ok']);; [[y for y in j] for x in i], i.itersize, j.itersize, i.finished, j.finished
a=np.zeros((2,0,3));; i,j,k=np.nested_iters(a,[[0],[2],[1]],['zerosize_ok','buffered']);; [[len(list(k)) for y in j] for x in i], [n.finished for n in (i,j,k)]
a=np.zeros((2,0,3));; i,j=np.nested_iters(a,[[0,2],[1]],['zerosize_ok','external_loop']);; [len(list(j)) for x in i], i.itersize, i.finished, j.finished
a=np.zeros((0,3));; it=np.nditer(a,['zerosize_ok','multi_index']);; it.remove_axis(0);; [it.multi_index for x in it], it.itersize, it.itviews[0].shape
a=np.zeros((0,3),'O');; it=np.nditer(a,['zerosize_ok','multi_index','refs_ok']);; it.remove_axis(1);; [it.multi_index for x in it], it.itersize, it.itviews[0].shape
a=np.arange(4);; i,j=np.nested_iters([a[:,None],a],[[0],[1]]);; [[(x.item(),y.item()) for x,y in j] for _ in i][1]
a=np.arange(12).reshape(2,3,2);; i,j=np.nested_iters(a,[[1],[0,2]]);; j.close();; i.close();; i.value
a=np.arange(6).reshape(2,3);; i,j=np.nested_iters(a,[[0],[1]],op_flags=['readwrite']);; [[y.__setitem__(...,y*2) for y in j] for x in i];; a
np.nested_iters()
np.nested_iters(np.arange(3))
""")
def test_nested_iters(line, late):
    same_line(line, late)


def test_warning_without_close():
    same_line(
        "a=np.array([1,2,3],'>i4');; it=np.nditer(a,[],[['readwrite','updateifcopy','nbo','aligned']]);; "
        "x=next(it);; x[...]=5;; del x;; del it;; a"
    )


@lines(r"""
dt=np.dtype('f4',metadata={'a':1});; it=np.nditer([np.arange(3),None],[],[['readonly','copy'],['writeonly','allocate']],op_dtypes=[dt,dt],casting='unsafe');; (it.dtypes[0] is dt,it.dtypes[1] is dt,it.operands[0].dtype is dt,it.operands[1].dtype is dt)
dt=np.dtype('f4',metadata={'a':1});; a=np.zeros(3,dt);; it=np.nditer([a,None]);; (it.dtypes[0] is dt,it.dtypes[1] is dt,it.operands[0].dtype is dt,it.operands[1].dtype is dt)
dt=np.dtype('f4',metadata={'a':1});; a=np.zeros(3,dt);; it=np.nditer([a,None]).copy();; (it.dtypes[0] is dt,it.dtypes[1] is dt)
""")
def test_dtype_objects(line, late):
    same_line(line, late)


@lines(r"""
a=np.arange(4.);; i=np.nditer([a[:-1],a[1:]],['copy_if_overlap'],[['readonly'],['readwrite']]);; j=i.copy();; i.close();; j[1][...]=9;; del j
a=np.arange(4.);; i=np.nditer([a[:-1],a[1:]],['copy_if_overlap'],[['readonly'],['readwrite']]);; j=i.copy();; i.close();; j.close();; del j
a=np.arange(4.);; i=np.nditer([a[:-1],a[1:]],['copy_if_overlap'],[['readonly'],['readwrite']]);; j=i.copy();; del i;; a
a=np.arange(4.);; i=np.nditer([a[:-1],a[1:]],['copy_if_overlap'],[['readonly'],['readonly']]);; j=i.copy();; del i
a=np.arange(3,dtype='>i2');; ops=[a,a[:]];; it=np.nditer(ops,[],[['readwrite','updateifcopy']]*2,['i2']*2);; f=[o.flags.writeable for o in ops];; [y.__setitem__(...,x+y) for x,y in it];; it.close();; f,ops
a=np.arange(3,dtype='>i2');; ops=[a,a];; it=np.nditer(ops,[],[['readwrite','updateifcopy']]*2,['i2']*2)
a=np.arange(3,dtype='>i2');; ops=[a,a,a[:]];; it=np.nditer(ops,[],[['readwrite','updateifcopy'],['readwrite'],['readwrite']],['i2',None,None]);; [o.flags.writeable for o in ops],[x.flags.writeable for x in it[:]]
a=np.arange(3,dtype='>i2');; ops=[a,a[:]];; i,j=np.nested_iters(ops,[[],[0]],op_flags=[['readwrite','updateifcopy']]*2,op_dtypes=['i2']*2);; [o.flags.writeable for o in ops]
""")
def test_copies_that_have_to_be_written_back(line, late):
    same_line(line, late)
