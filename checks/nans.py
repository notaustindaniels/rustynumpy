import itertools, sys, importlib, json
s=importlib.import_module(sys.argv[1]+"._core._simd")
for target,t in s.targets.items():
    if t is None:continue
    for w in (32,64):
        k="f"+str(w)
        u="u"+str(w)
        b="b"+str(w)
        n=getattr(t,"nlanes_"+k)
        m=getattr(t,"cvt_"+b+"_"+u)(getattr(t,"setall_"+u)(-1))
        cast=getattr(t,"reinterpret_"+k+"_"+u)
        bits=getattr(t,"reinterpret_"+u+"_"+k)
        sign=1<<(w-1)
        quiet=1<<(22 if w==32 else 51)
        inf=0x7f800000 if w==32 else 0x7ff0000000000000
        one=0x3f800000 if w==32 else 0x3ff0000000000000
        zero=getattr(t,"zero_"+k)()
        def f(x):
            return cast(getattr(t,"setall_"+u)(x))
        def rec(op,i,*args):
            s.clear_floatstatus()
            y=getattr(t,op+"_"+k)(*args)
            flags=s.get_floatstatus()
            as_int=bits(y)[0]
            print(json.dumps([target,k,op,i,flags,["-" if as_int&sign else "+",as_int&255, bool(as_int & quiet)]]))
        for i,(x,y) in enumerate(itertools.product([inf+1,inf+1+quiet],[inf+2,inf+2+quiet])):
            a,bv=f(x),f(y|sign)
            for op in ["add","sub","mul","div","max","min","maxp","minp","maxn","minn"]:
                rec(op,i,a,bv)
            for op in ["ifadd","ifsub","ifdiv"]:
                rec(op,i,m,a,bv,zero)
            rec("ifdivz",i,m,a,bv)
        for i,(x,y,z) in enumerate(itertools.product([one,inf+1,inf+1+quiet],[one,inf+2,inf+2+quiet],[one,inf+3,inf+3+quiet])):
            for op in ["muladd","mulsub","nmuladd","nmulsub","muladdsub"]:
                rec(op,i,f(x),f(y),f(z))
