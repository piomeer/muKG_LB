"""检查论文 tex 的引用、标签、文献键和括号。在仓库根目录运行；无输出即通过。"""
import re,sys,pathlib as p
b=p.Path(sys.argv[1] if len(sys.argv)>1 else 'docs/thesis/overleaf')
bib=set(re.findall(r'@\w+\{([^,\s]+)',(b/'references.bib').read_text()))
def rd(f): return re.sub(r'(?<!\\)%.*','',f.read_text())
def refs(s): return set(re.findall(r'\\(?:eq|page|auto)?ref\{([^}]+)\}',s))
for m in ('main_ja','main_en','main_ja_ch01_ch03'):
    t={m:rd(b/f'{m}.tex')}
    for c in re.findall(r'\\input\{chapters/(\w+)\}',t[m]): t[c]=rd(b/f'chapters/{c}.tex')
    a=''.join(t.values()); lab=re.findall(r'\\label\{([^}]+)\}',a)
    cite={k.strip() for g in re.findall(r'\\cite\w*\{([^}]+)\}',a) for k in g.split(',')}
    for n,x in (('未定义引用',refs(a)-set(lab)),('重复标签',{i for i in lab if lab.count(i)>1}),('缺文献',cite-bib)):
        if x: print(m,n,sorted(x))
    for k,s in t.items():
        s=re.sub(r'\\[{}]','',s)
        if s.count('{')!=s.count('}'): print(k,'花括号不配对',s.count('{'),s.count('}'))
        if s.count('（')!=s.count('）'): print(k,'全角括号不配对',s.count('（'),s.count('）'))
