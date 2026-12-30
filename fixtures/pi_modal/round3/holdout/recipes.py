"""Fresh self-authored repair fixtures. No historical/public merged-fix claim.

Each module family has two distinct seeded defects and an independently written
correct implementation. Inputs are restricted by each public contract.
"""
from textwrap import dedent

RECIPES = {}
def add(name, description, reference, alternative, defects, cases, difficulty='bounded', split='final'):
    reference, alternative = dedent(reference).lstrip(), dedent(alternative).lstrip()
    variants=[]
    for label, old, new in defects:
        assert reference.count(old)==1, (name,label,old)
        variants.append({'id':label,'source':reference.replace(old,new),'defect':label})
    RECIPES[name]={'description':description,'reference':reference,'alternative':alternative,
                   'variants':variants,'inputs':cases,'difficulty':difficulty,'split':split}

add('case-preserving-replacement',
    'Replace every nonoverlapping case-insensitive occurrence of nonempty ASCII `needle` in `text` with `replacement`. A fully uppercase match uppercases the replacement; a title-case match title-cases it; all other matches use replacement unchanged. Advance over the full match and leave unmatched text exact. All three inputs are ASCII strings.',
    '''
    def repair(d):
        text, needle, replacement = d['text'], d['needle'], d['replacement']
        out=[]; i=0
        while i<len(text):
            token=text[i:i+len(needle)]
            if token.lower()==needle.lower():
                out.append(replacement.upper() if token.isupper() else replacement.title() if token.istitle() else replacement)
                i+=len(needle)
            else:
                out.append(text[i]); i+=1
        return ''.join(out)
    ''',
    '''
    import re
    def repair(d):
        def change(m):
            s=m.group(0)
            if s.isupper(): return d['replacement'].upper()
            if s.istitle(): return d['replacement'].title()
            return d['replacement']
        return re.sub(re.escape(d['needle']), change, d['text'], flags=re.I)
    ''',
    [('uppercase-style', 'replacement.upper() if token.isupper()', 'replacement if token.isupper()'),
     ('title-style', 'replacement.title() if token.istitle()', 'replacement if token.istitle()')],
    [{'text':s,'needle':'cat','replacement':'dog'} for s in ['CAT cat','Cat cat','CAT! CAT','Cat/Cat','cAt CAT Cat','scatter cat','none','']])

add('common-indentation',
    'Remove the minimum leading ASCII-space count among nonblank lines from every nonblank line of `lines`. Blank/space-only lines become empty strings. Preserve trailing spaces on nonblank lines. Empty input returns []. Inputs are strings containing no tabs.',
    '''
    def repair(d):
        lines=d['lines']; active=[s for s in lines if s.strip(' ')]
        margin=min((len(s)-len(s.lstrip(' ')) for s in active), default=0)
        return [s[margin:] if s.strip(' ') else '' for s in lines]
    ''',
    '''
    def repair(d):
        width=None
        for line in d['lines']:
            if not line.strip(' '): continue
            n=0
            for c in line:
                if c!=' ': break
                n+=1
            width=n if width is None else min(width,n)
        return [line[(width or 0):] if line.strip(' ') else '' for line in d['lines']]
    ''',
    [('blank-margin', 'active=[s for s in lines if s.strip(\' \')]', 'active=lines'),
     ('trailing-spaces', "s[margin:] if s.strip(' ') else ''", "s[margin:].rstrip(' ') if s.strip(' ') else ''")],
    [{'lines':x} for x in [[' ','  a','    b'],['',' a','  b'],['  a  ','    b '],[' x ',' y  '],[],[' ',''],['a',' b']]])

add('natural-sort',
    'Return `names` in stable natural order: split ASCII digit runs into integer tokens, compare nondigit tokens case-insensitively. Text tokens sort before numeric tokens at the same position. Equal token sequences preserve input order (including leading-zero and case ties). Inputs are ASCII strings.',
    '''
    import re
    def repair(d):
        def key(s):
            return [(1,int(x)) if x.isdigit() else (0,x.lower()) for x in re.split(r'([0-9]+)',s) if x]
        return sorted(d['names'], key=key)
    ''',
    '''
    def repair(d):
        def tokens(s):
            out=[]; i=0
            while i<len(s):
                numeric='0'<=s[i]<='9'; j=i+1
                while j<len(s) and ('0'<=s[j]<='9')==numeric: j+=1
                part=s[i:j]; out.append((1,int(part)) if numeric else (0,part.casefold())); i=j
            return out
        return sorted(d['names'],key=tokens)
    ''',
    [('lexical-digits', '(1,int(x))', '(1,x)'),
     ('case-tie', '(0,x.lower())', '(0,x)')],
    [{'names':x} for x in [['f10','f2'],['z20','z3','z1'],['b','A','a','B'],['Z9','a2','B1'],['x01','x1','x001'],[],['2','a','10']]])

add('coordinate-transpose',
    'Transpose ragged `rows`: output one row for each column up to the longest input row, using `fill` for missing cells. Preserve real None values. Empty rows/input are allowed; cell values are JSON values.',
    '''
    def repair(d):
        rows=d['rows']; width=max(map(len,rows),default=0)
        return [[row[c] if c<len(row) else d['fill'] for row in rows] for c in range(width)]
    ''',
    '''
    def repair(d):
        result=[]
        for r,row in enumerate(d['rows']):
            while len(result)<len(row): result.append([d['fill'] for _ in d['rows']])
            for c,value in enumerate(row): result[c][r]=value
        return result
    ''',
    [('shortest-width', 'width=max(map(len,rows),default=0)', 'width=min(map(len,rows),default=0)'),
     ('none-is-missing', "row[c] if c<len(row) else d['fill']", "row[c] if c<len(row) and row[c] is not None else d['fill']")],
    [{'rows':x,'fill':'_'} for x in [[[1,2],[3]],[[1],[],[2,3]],[[None,1],[2,None]],[[None],[None]],[],[[],[]],[[1,2],[3,4]]]])

add('sparse-vector-dot',
    'Compute the dot product of sparse vectors `left` and `right`, each a list of [index, integer_value]. Repeated nonnegative integer indices are summed within each vector before multiplication. Ignore zero totals. Return an integer; empty vectors yield 0.',
    '''
    def repair(d):
        def collect(items):
            result={}
            for key,value in items: result[key]=result.get(key,0)+value
            return result
        a,b=collect(d['left']),collect(d['right'])
        return sum(value*b.get(key,0) for key,value in a.items())
    ''',
    '''
    def repair(d):
        return sum(x*y for i,x in d['left'] for j,y in d['right'] if i==j)
    ''',
    [('last-value-wins','result[key]=result.get(key,0)+value','result[key]=value'),
     ('absolute-products','value*b.get(key,0)','abs(value*b.get(key,0))')],
    [{'left':a,'right':b} for a,b in [([[1,2],[1,3]],[[1,4]]),([[0,1]],[[0,2],[0,5]]),([[1,-3]],[[1,2]]),([[0,2],[2,-4]],[[0,1],[2,3]]),([],[[0,2]]),([[2,3]],[[1,4]]),([[0,3],[0,-3]],[[0,7]])]])

add('polynomial-product',
    'Multiply integer polynomials `a` and `b`, represented by coefficients in ascending power order. Trim trailing zero coefficients; represent every zero polynomial, including empty input, as [0]. Preserve interior zeros and signs.',
    '''
    def repair(d):
        a,b=d['a'],d['b']
        result=[0]*max(1,len(a)+len(b)-1)
        for i,x in enumerate(a):
            for j,y in enumerate(b): result[i+j]+=x*y
        while len(result)>1 and result[-1]==0: result.pop()
        return result
    ''',
    '''
    def repair(d):
        terms={}
        for i in range(len(d['a'])):
            for j in range(len(d['b'])): terms[i+j]=terms.get(i+j,0)+d['a'][i]*d['b'][j]
        degree=max((k for k,v in terms.items() if v),default=0)
        return [terms.get(k,0) for k in range(degree+1)]
    ''',
    [('overwrite-collision','result[i+j]+=x*y','result[i+j]=x*y'),
     ('keep-trailing-zero','while len(result)>1 and result[-1]==0:', 'while False:')],
    [{'a':a,'b':b} for a,b in [([1,1],[1,1]),([2,3],[4,-1]),([1,0],[2]),([0,0],[1,2]),([],[]),([1,0,1],[1,-1]),([0],[7])]])

add('range-difference',
    'Return the sorted maximal nonempty half-open integer intervals in the union of `ranges` after removing the union of `cuts`. Each interval is [start,end]; ignore intervals with start>=end. Merge overlapping or touching survivors. Negative endpoints are valid.',
    '''
    def repair(d):
        def union(items):
            out=[]
            for a,b in sorted(items):
                if a>=b: continue
                if out and a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)
                else: out.append([a,b])
            return out
        pieces=union(d['ranges'])
        for c,e in union(d['cuts']):
            next_pieces=[]
            for a,b in pieces:
                if e<=a or c>=b: next_pieces.append([a,b]); continue
                if a<c: next_pieces.append([a,c])
                if e<b: next_pieces.append([e,b])
            pieces=next_pieces
        return union(pieces)
    ''',
    '''
    def repair(d):
        points=sorted({v for pair in d['ranges']+d['cuts'] for v in pair})
        out=[]
        for a,b in zip(points,points[1:]):
            included=any(x<=a and b<=y for x,y in d['ranges'] if x<y)
            removed=any(x<=a and b<=y for x,y in d['cuts'] if x<y)
            if included and not removed:
                if out and out[-1][1]==a: out[-1][1]=b
                else: out.append([a,b])
        return out
    ''',
    [('drop-right-fragment','if e<b: next_pieces.append([e,b])','if False: next_pieces.append([e,b])'),
     ('touching-unmerged','a<=out[-1][1]','a<out[-1][1]')],
    [{'ranges':a,'cuts':b} for a,b in [([[0,10]],[[3,5]]),([[-4,8]],[[0,2]]),([[0,2],[2,5]],[]),([[0,1],[1,2],[2,4]],[]),([[0,8],[4,12]],[[2,10]]),([],[[1,2]]),([[3,1],[0,4]],[[4,6]]),([[0,20]],[[2,5],[4,8],[10,12]])]],'long')

add('directory-size-fold',
    'Aggregate file byte sizes from `files`, a list of {path,size} with nonnegative integer size and normalized relative POSIX file paths (no empty, dot or dot-dot segments). Sum duplicate file entries. Return a mapping from each ancestor directory (root key "") to bytes, including root even for no files. Files themselves are never keys.',
    '''
    def repair(d):
        result={'':0}
        for row in d['files']:
            parts=row['path'].split('/')[:-1]
            result['']+=row['size']
            for i in range(1,len(parts)+1):
                key='/'.join(parts[:i]); result[key]=result.get(key,0)+row['size']
        return result
    ''',
    '''
    def repair(d):
        paths=[(r['path'].split('/')[:-1],r['size']) for r in d['files']]
        directories={''}
        for parts,size in paths:
            directories.update('/'.join(parts[:n]) for n in range(1,len(parts)+1))
        return {key:sum(size for parts,size in paths if not key or parts[:len(key.split('/'))]==key.split('/')) for key in directories}
    ''',
    [('skip-top-directory','range(1,len(parts)+1)','range(2,len(parts)+1)'),
     ('overwrite-total',"result[key]=result.get(key,0)+row['size']","result[key]=row['size']")],
    [{'files':x} for x in [[{'path':'a/b/f','size':3}], [{'path':'p/f','size':2}], [{'path':'a/f','size':2},{'path':'a/g','size':5}], [{'path':'x/y/a','size':4},{'path':'x/y/a','size':6}],[],[{'path':'root.txt','size':7}], [{'path':'a/b/x','size':2},{'path':'a/c/y','size':3},{'path':'ab/z','size':9}]]], 'long')

add('cartesian-page',
    'Return a page of the Cartesian product of `axes` (lists of JSON values), in nested-loop order with the last axis varying fastest. `offset` and `limit` are nonnegative integers. Return {rows, total, next_offset}; next_offset is offset+row_count only if more rows remain, otherwise None. Empty axes list has one empty tuple []; any empty member axis makes total 0. Offsets beyond total return no rows and None. Avoid materializing unrequested product rows.',
    '''
    import math
    def repair(d):
        axes=d['axes']; total=math.prod(map(len,axes)); start=d['offset']; stop=min(total,start+d['limit']); rows=[]
        for ordinal in range(start,stop):
            indices=[]; remaining=ordinal
            for axis in reversed(axes):
                remaining,index=divmod(remaining,len(axis)); indices.append(index)
            rows.append([axis[index] for axis,index in zip(axes,reversed(indices))])
        return {'rows':rows,'total':total,'next_offset':stop if start<total and stop<total else None}
    ''',
    '''
    import math
    def repair(d):
        axes=d['axes']; count=math.prod(len(a) for a in axes); rows=[]
        for number in range(d['offset'],min(count,d['offset']+d['limit'])):
            row=[]
            for i,axis in enumerate(axes):
                stride=math.prod(len(a) for a in axes[i+1:]); row.append(axis[(number//stride)%len(axis)])
            rows.append(row)
        end=d['offset']+len(rows)
        return {'rows':rows,'total':count,'next_offset':end if end<count else None}
    ''',
    [('first-axis-fastest','for axis in reversed(axes):','for axis in axes:'),
     ('missing-empty-product','total=math.prod(map(len,axes))','total=math.prod(map(len,axes)) if axes else 0')],
    [{'axes':a,'offset':o,'limit':l} for a,o,l in [([[1,2],['a','b','c']],1,3),([[1,2,3],['a','b']],2,3),([],0,2),([],0,1),([[],[1]],0,3),([[1],[2]],4,2),([[0,1],[2,3]],0,0),([[1,2]],0,2)]], 'long')

add('nested-record-projection',
    'Project each mapping in `records` into a mapping keyed by the strings in `fields`. A field is a nonempty dot-separated mapping-key path (keys themselves contain no dots). Traverse mappings only; use `default` for absent keys or nonmapping intermediates. Existing None/False/0 values must be preserved. Fields and records preserve input order; do not mutate inputs.',
    '''
    def repair(d):
        out=[]
        for record in d['records']:
            result={}
            for field in d['fields']:
                value=record
                for key in field.split('.'):
                    if not isinstance(value,dict) or key not in value:
                        value=d['default']; break
                    value=value[key]
                result[field]=value
            out.append(result)
        return out
    ''',
    '''
    def repair(d):
        missing=object()
        def lookup(value,parts):
            if not parts: return value
            if not isinstance(value,dict): return missing
            if parts[0] not in value: return missing
            return lookup(value[parts[0]],parts[1:])
        rows=[]
        for record in d['records']:
            row={}
            for field in d['fields']:
                value=lookup(record,field.split('.')); row[field]=d['default'] if value is missing else value
            rows.append(row)
        return rows
    ''',
    [('falsey-as-missing','result[field]=value',"result[field]=value or d['default']"),
     ('nonmapping-descent',"not isinstance(value,dict) or key not in value", "key not in value")],
    [{'records':r,'fields':f,'default':'missing'} for r,f in [([{'a':{'b':0}}],['a.b']),([{'x':False,'y':None}],['x','y']),([{'a':None}],['a.b']),([{'a':2}],['a.b']),([{'a':{'b':3}},{}],['a.b','a.c']),([],['a']),([{'a':{'b':{'c':4}}}],['a.b.c','a.b']),([{}],[])]], 'long')

add('run-length-roundtrip',
    'Return {runs, decoded}: encode string `text` as consecutive [character,count] runs, and independently decode `runs`, which contains [single-character-string, positive-integer-count] pairs. Counts may exceed 9; empty input is valid. Preserve case and Unicode characters.',
    '''
    def repair(d):
        out=[]
        for c in d['text']:
            if out and out[-1][0]==c: out[-1][1]+=1
            else: out.append([c,1])
        return {'runs':out,'decoded':''.join(c*n for c,n in d['runs'])}
    ''',
    '''
    from itertools import groupby
    def repair(d):
        return {'runs':[[c,len(list(items))] for c,items in groupby(d['text'])], 'decoded':''.join(''.join([c]*n) for c,n in d['runs'])}
    ''',
    [('case-collapse','out[-1][0]==c','out[-1][0].lower()==c.lower()'),
     ('single-digit-count','c*n for c,n', 'c*(n%10) for c,n')],
    [{'text':s,'runs':r} for s,r in [('aA',[]),('BBbB',[]),('',[['z',12]]),('a',[['x',20],['y',2]]),('😀😀é', [['😀',2]]),('',[]),('aaabcc', [['a',3],['b',1]])]])

add('histogram-rebin',
    'Given strictly increasing numeric `edges`, return counts for half-open bins [edge[i],edge[i+1]), with the final bin including the last edge. Ignore `values` outside the edge range. There are at least two edges; values and edges are finite numbers. Return one integer per bin.',
    '''
    from bisect import bisect_right
    def repair(d):
        edges=d['edges']; result=[0]*(len(edges)-1)
        for value in d['values']:
            if value<edges[0] or value>edges[-1]: continue
            index=min(bisect_right(edges,value)-1,len(result)-1)
            result[index]+=1
        return result
    ''',
    '''
    def repair(d):
        e=d['edges']
        return [sum(a<=v and (v<b or i==len(e)-2 and v==b) for v in d['values']) for i,(a,b) in enumerate(zip(e,e[1:]))]
    ''',
    [('drop-final-edge','value>edges[-1]','value>=edges[-1]'),
     ('interior-edge-left','bisect_right(edges,value)-1','__import__(\'bisect\').bisect_left(edges,value)-1')],
    [{'edges':e,'values':v} for e,v in [([0,1,2],[2]),([-2,0,2],[2,2]),([0,1,2],[1]),([0,2,5],[2,2,3]),([0,1],[-1,0,0.5,1,2]),([1,3,4],[]),([-1,0,1],[-1,0,1])]])

add('queue-drain',
    'Process `operations` on an initially empty FIFO queue. An operation is ["put", value], ["take", nonnegative_integer_count], or ["peek"]. For take, append a list of up to count oldest items to `outputs`; peek appends the oldest item or None. Return {remaining, outputs}. Values are arbitrary JSON.',
    '''
    def repair(d):
        queue=[]; outputs=[]
        for op in d['operations']:
            if op[0]=='put': queue.append(op[1])
            elif op[0]=='peek': outputs.append(queue[0] if queue else None)
            else:
                count=op[1]; outputs.append(queue[:count]); del queue[:count]
        return {'remaining':queue,'outputs':outputs}
    ''',
    '''
    from collections import deque
    def repair(d):
        queue=deque(); output=[]
        for op in d['operations']:
            if op[0]=='put': queue.append(op[1])
            elif op[0]=='take': output.append([queue.popleft() for _ in range(min(op[1],len(queue)))])
            else: output.append(next(iter(queue),None))
        return {'remaining':list(queue),'outputs':output}
    ''',
    [('zero-takes-all','count=op[1]','count=op[1] or len(queue)'),
     ('peek-removes','queue[0] if queue else None','queue.pop(0) if queue else None')],
    [{'operations':x} for x in [[['put',1],['take',0]],[['put',2],['put',3],['take',0],['peek']],[['put',1],['peek'],['take',1]],[['put',2],['peek'],['peek']],[['take',3],['peek']],[['put',False],['take',4]],[]]])

add('circular-rotation',
    'Rotate nonempty or empty list `items` right by integer `steps` (negative means left); reduce steps modulo length. Return {rotated, original_indices}, where original_indices[i] is the source index of rotated[i]. Empty input returns two empty lists.',
    '''
    def repair(d):
        items=d['items']; n=len(items)
        if not n: return {'rotated':[],'original_indices':[]}
        k=d['steps']%n
        indices=[(i-k)%n for i in range(n)]
        return {'rotated':[items[i] for i in indices],'original_indices':indices}
    ''',
    '''
    def repair(d):
        pairs=list(enumerate(d['items']))
        if pairs:
            count=d['steps']%len(pairs)
            for _ in range(count): pairs.insert(0,pairs.pop())
        return {'rotated':[v for i,v in pairs],'original_indices':[i for i,v in pairs]}
    ''',
    [('left-instead-right','(i-k)%n','(i+k)%n'),
     ('lose-source-indices',"'original_indices':indices","'original_indices':list(range(n))")],
    [{'items':a,'steps':k} for a,k in [([1,2,3],1),(['a','b','c','d'],1),([4,5],1),([1,1,1],-1),([],5),([9],-8),([0,1,2,3,4],12)]])

add('weighted-choice-grid',
    'Map each integer in `positions` to an item using cumulative nonnegative integer `weights`. Positions are zero-based within total weight. Return None for positions below 0 or >=total. Zero-weight items occupy no positions. `items` and `weights` have equal length. Return a list in position order.',
    '''
    def repair(d):
        ends=[]; total=0
        for weight in d['weights']: total+=weight; ends.append(total)
        out=[]
        for position in d['positions']:
            value=None
            if 0<=position<total:
                for item,end in zip(d['items'],ends):
                    if position<end: value=item; break
            out.append(value)
        return out
    ''',
    '''
    from bisect import bisect_right
    from itertools import accumulate
    def repair(d):
        ends=list(accumulate(d['weights'])); total=sum(d['weights'])
        return [d['items'][bisect_right(ends,p)] if 0<=p<total else None for p in d['positions']]
    ''',
    [('inclusive-boundary','position<end','position<=end'),
     ('negative-is-valid','0<=position<total','position<total')],
    [{'items':a,'weights':w,'positions':p} for a,w,p in [(['a','b'],[2,3],[2]),(['a','b','c'],[0,1,2],[0,1]),(['a'],[2],[-1]),(['a','b'],[1,1],[-3,0]),([],[],[-1,0]),(['x','y'],[0,0],[0]),(['a','b'],[2,1],[0,1,2,3])]])

add('prefix-restoration',
    'Expand a prefix-compressed sequence `entries`, each [prefix_length, suffix_string]. Start with previous="". Each new string is previous[:prefix_length]+suffix. Raise ValueError if prefix_length is negative or greater than previous length; validate the entire sequence. Return all expanded strings. prefix_length is an integer.',
    '''
    def repair(d):
        previous=''; out=[]
        for count,suffix in d['entries']:
            if count<0 or count>len(previous): raise ValueError('invalid prefix')
            previous=previous[:count]+suffix; out.append(previous)
        return out
    ''',
    '''
    def repair(d):
        rows=['']
        for count,tail in d['entries']:
            if count not in range(len(rows[-1])+1): raise ValueError('invalid prefix')
            rows.append(''.join(list(rows[-1])[:count])+tail)
        return rows[1:]
    ''',
    [('accept-overlong','count>len(previous)','False'),
     ('off-by-one-prefix','previous[:count]+suffix','previous[:count+1]+suffix')],
    [{'entries':e} for e in [[[1,'a']],[[0,'ab'],[3,'c']],[[0,'abc'],[1,'z']],[[0,'hello'],[2,'p']],[],[[0,'ab'],[2,'c'],[0,'x']],[[0,''],[-1,'a']]]])

add('record-join',
    'Perform a stable left join of `left` and `right` records on `key`. Emit {left:record,right:record_or_None}. For each left record, emit every matching right record in right input order, including duplicate keys. Missing keys never match, even each other; explicit None keys match. Preserve left order and input records.',
    '''
    def repair(d):
        out=[]; key=d['key']
        for left in d['left']:
            matches=[right for right in d['right'] if key in left and key in right and left[key]==right[key]]
            for right in matches or [None]: out.append({'left':left,'right':right})
        return out
    ''',
    '''
    def repair(d):
        output=[]; key=d['key']
        for left in d['left']:
            found=False
            for right in d['right']:
                if key in left and key in right and left[key]==right[key]:
                    output.append({'left':left,'right':right}); found=True
            if not found: output.append({'left':left,'right':None})
        return output
    ''',
    [('duplicate-right-truncation','for right in matches or [None]:','for right in matches[:1] or [None]:'),
     ('missing-keys-match','key in left and key in right and left[key]==right[key]','left.get(key)==right.get(key)')],
    [{'key':'id','left':l,'right':r} for l,r in [([{'id':1}],[{'id':1,'v':'a'},{'id':1,'v':'b'}]),([{'id':2}],[{'id':2},{'id':2},{'id':2}]),([{}],[{}]),([{}, {'id':None}],[{}, {'id':None}]),([],[]),([{'id':1}],[]),([{'id':2},{'id':1}],[{'id':1}])]])

add('trie-completion',
    'Return unique strings in `words` beginning with exact case-sensitive `prefix`, sorted by (length, lexicographic_value), limited to nonnegative integer `limit`. Empty prefix matches all words. Preserve Unicode strings as exact Python strings.',
    '''
    def repair(d):
        matches={word for word in d['words'] if word.startswith(d['prefix'])}
        return sorted(matches,key=lambda word:(len(word),word))[:d['limit']]
    ''',
    '''
    def repair(d):
        out=[]
        for word in d['words']:
            if word[:len(d['prefix'])]==d['prefix'] and word not in out: out.append(word)
        out.sort(); out.sort(key=len)
        return out[:d['limit']]
    ''',
    [('lexicographic-before-length','(len(word),word)','(word,len(word))'),
     ('duplicates-retained',"matches={word for word in d['words'] if word.startswith(d['prefix'])}","matches=[word for word in d['words'] if word.startswith(d['prefix'])]")],
    [{'words':w,'prefix':p,'limit':n} for w,p,n in [(['abcd','az','a'],'a',5),(['long','z','bb'],'',3),(['ab','ab','ac'],'a',4),(['x','x','x','xy'],'x',2),([], '',2),(['A','a'],'a',5),(['a','b'],'',0)]])

add('relative-path-stack',
    'Normalize a relative POSIX `path` lexically: remove empty and dot segments, resolve each dot-dot against a preceding ordinary segment, preserve unmatched leading dot-dot segments. Return "." if empty. A trailing slash has no special meaning. Input is a string with no initial slash; perform no filesystem access.',
    '''
    def repair(d):
        stack=[]
        for part in d['path'].split('/'):
            if part in ('','.'): continue
            if part=='..' and stack and stack[-1]!='..': stack.pop()
            else: stack.append(part)
        return '/'.join(stack) or '.'
    ''',
    '''
    def repair(d):
        parts=[p for p in d['path'].split('/') if p and p!='.']
        i=1
        while i<len(parts):
            if parts[i]=='..' and parts[i-1]!='..': del parts[i-1:i+1]; i=max(1,i-1)
            else: i+=1
        return '/'.join(parts) if parts else '.'
    ''',
    [('collapse-leading-parents',"stack[-1]!='..'",'True'),
     ('empty-not-dot',"'/'.join(stack) or '.'","'/'.join(stack)")],
    [{'path':p} for p in ['../../a','../../../x/y','a/..','./','a/b/../../c','../a/../b','a//b/./c','']])

add('delimiter-split',
    'Split string `text` on delimiter `|` outside double quotes. Quotes toggle quoted state and are removed; doubled double quotes inside quotes become one literal quote. Keep empty fields, including trailing ones. Unmatched quote raises ValueError. All other characters including backslashes are literal.',
    '''
    def repair(d):
        fields=[]; buffer=[]; quoted=False; i=0; text=d['text']
        while i<len(text):
            c=text[i]
            if c=='"':
                if quoted and i+1<len(text) and text[i+1]=='"': buffer.append('"'); i+=2; continue
                quoted=not quoted
            elif c=='|' and not quoted: fields.append(''.join(buffer)); buffer=[]
            else: buffer.append(c)
            i+=1
        if quoted: raise ValueError('unmatched quote')
        fields.append(''.join(buffer)); return fields
    ''',
    '''
    def repair(d):
        text=iter(d['text']); quoted=False; pending=None; out=['']
        while True:
            if pending is not None: c=pending; pending=None
            else:
                try: c=next(text)
                except StopIteration: break
            if c=='"':
                if not quoted: quoted=True
                else:
                    try: following=next(text)
                    except StopIteration: quoted=False; break
                    if following=='"': out[-1]+='"'
                    else: quoted=False; pending=following
            elif c=='|' and not quoted: out.append('')
            else: out[-1]+=c
        if quoted: raise ValueError('unmatched quote')
        return out
    ''',
    [('quoted-delimiter','c==\'|\' and not quoted',"c=='|'"),
     ('ignore-unmatched',"if quoted: raise ValueError('unmatched quote')",'if False: raise ValueError(\'unmatched quote\')')],
    [{'text':s} for s in ['a|"b|c"','"x|y"|z','"unterminated','a|"open','a||','"a""b"|c','','""']])

# Fresh development families have no semantic overlap with final or training.
add('rational-format',
    'Reduce integer `numerator`/nonzero integer `denominator` to coprime terms with positive denominator. Return "n/d", except denominator 1 returns "n". Zero is "0".',
    '''
    import math
    def repair(d):
        n,b=d['numerator'],d['denominator']; g=math.gcd(n,b); n//=g; b//=g
        if b<0: n=-n; b=-b
        return str(n) if b==1 else f'{n}/{b}'
    ''',
    '''
    from fractions import Fraction
    def repair(d):
        return str(Fraction(d['numerator'],d['denominator']))
    ''',
    [('negative-denominator','if b<0: n=-n; b=-b','if False: n=-n; b=-b'),('unreduced','g=math.gcd(n,b)','g=1')],
    [{'numerator':n,'denominator':b} for n,b in [(1,-2),(3,-4),(2,4),(6,9),(0,4),(-4,-2),(4,2)]],split='dev')

add('adjacent-pair-reduction',
    'Repeatedly remove adjacent equal character pairs from string `text` until no such pair remains. Return the unique stack-reduction result. Matching is case-sensitive.',
    '''
    def repair(d):
        stack=[]
        for c in d['text']:
            if stack and stack[-1]==c: stack.pop()
            else: stack.append(c)
        return ''.join(stack)
    ''',
    '''
    def repair(d):
        s=d['text']
        while True:
            for i in range(len(s)-1):
                if s[i]==s[i+1]: s=s[:i]+s[i+2:]; break
            else: return s
    ''',
    [('case-insensitive','stack[-1]==c','stack[-1].lower()==c.lower()'),('no-cascade','stack.pop()','stack.clear()')],
    [{'text':s} for s in ['aA','bBxx','abccbd','xyzzyp','abba','','aaaa','abbaca']],split='dev')

add('zero-fill-grid',
    'In a rectangular integer matrix `rows`, set to zero every cell in any row or column that originally contained a zero. Return a fresh matrix. Empty matrix and zero-width rows are valid.',
    '''
    def repair(d):
        rows=d['rows']; zr={r for r,row in enumerate(rows) if 0 in row}; zc={c for row in rows for c,v in enumerate(row) if v==0}
        return [[0 if r in zr or c in zc else v for c,v in enumerate(row)] for r,row in enumerate(rows)]
    ''',
    '''
    def repair(d):
        rows=d['rows']; out=[row[:] for row in rows]
        for r,row in enumerate(rows):
            for c,v in enumerate(row):
                if v==0:
                    for j in range(len(row)): out[r][j]=0
                    for i in range(len(rows)): out[i][c]=0
        return out
    ''',
    [('rows-only','r in zr or c in zc','r in zr'),('columns-only','r in zr or c in zc','c in zc')],
    [{'rows':x} for x in [[[1,2],[0,3]],[[1,0],[2,3]],[[0,1,2],[3,4,5]],[[1,2,3],[4,0,6]],[],[[],[]],[[1,2],[3,4]]]],split='dev')

add('percent-rank',
    'For each numeric value in `values`, return the fraction of other positions with strictly smaller values, using denominator n-1. Equal values have equal ranks. For n<=1 return a same-length list of 0. Values are finite integers.',
    '''
    def repair(d):
        a=d['values']; n=len(a)
        return [sum(y<x for y in a)/(n-1) if n>1 else 0 for x in a]
    ''',
    '''
    from bisect import bisect_left
    def repair(d):
        values=d['values']; ordered=sorted(values)
        if len(values)<2: return [0]*len(values)
        return [bisect_left(ordered,v)/(len(values)-1) for v in values]
    ''',
    [('ties-included','sum(y<x for y in a)','(sum(y<=x for y in a)-1)'),('wrong-denominator','/(n-1)','/n')],
    [{'values':a} for a in [[2,2,3],[1,1,1],[1,2,3],[3,1],[4],[],[-2,0,-2,4]]],split='dev')

add('word-initials',
    'Return initials for each string in `names`: split on whitespace, ignore tokens made solely of ASCII hyphens, and use the uppercase first character of every remaining token. Keep hyphenated words as one token. Empty names yield empty strings.',
    '''
    def repair(d):
        return [''.join(token[0].upper() for token in name.split() if token.strip('-')) for name in d['names']]
    ''',
    '''
    def repair(d):
        results=[]
        for name in d['names']:
            letters=[]
            for token in name.split():
                if any(c!='-' for c in token): letters.append(token[:1].upper())
            results.append(''.join(letters))
        return results
    ''',
    [('hyphen-token','if token.strip(\'-\')','if token'),('case-preservation','token[0].upper()','token[0]')],
    [{'names':n} for n in [['Ada - Lovelace'],['A -- B'],['ada lovelace'],['lin chen'],['Jean-Luc Picard'],['','   '],[]]],split='dev')

add('matrix-diagonals',
    'Return anti-diagonals of rectangular `rows` in increasing row+column order. Within each diagonal, use increasing row index. Empty or zero-width matrix returns []. Preserve cell values.',
    '''
    def repair(d):
        rows=d['rows']; h=len(rows); w=len(rows[0]) if h else 0
        if not h or not w: return []
        return [[rows[r][s-r] for r in range(h) if 0<=s-r<w] for s in range(h+w-1)]
    ''',
    '''
    def repair(d):
        out={}
        for r,row in enumerate(d['rows']):
            for c,value in enumerate(row): out.setdefault(r+c,[]).append(value)
        return [out[k] for k in sorted(out)]
    ''',
    [('reverse-diagonal','for r in range(h) if','for r in reversed(range(h)) if'),('missing-last','range(h+w-1)','range(h+w-2)')],
    [{'rows':a} for a in [[[1,2],[3,4]],[[1,2,3],[4,5,6]],[[1]],[[1,2]],[],[[],[]],[[1],[2],[3]]]],split='dev')

add('indexed-selection',
    'Select from list `items` at integer `indices`, supporting Python-style negative indices. Omit out-of-bounds requests entirely; preserve repeated requests and request order. Empty input is valid.',
    '''
    def repair(d):
        a=d['items']; n=len(a)
        return [a[i] for i in d['indices'] if -n<=i<n]
    ''',
    '''
    def repair(d):
        result=[]
        for index in d['indices']:
            try: result.append(d['items'][index])
            except IndexError: pass
        return result
    ''',
    [('drop-negatives','-n<=i<n','0<=i<n'),('drop-duplicates',"for i in d['indices']", "for i in dict.fromkeys(d['indices'])")],
    [{'items':a,'indices':i} for a,i in [([1,2],[-1]),(['a','b','c'],[-3,-2]),([1,2],[0,0,1]),([3],[0,0,0]),([],[-1,0]),([4,5],[-3,2]),([7,8],[1,0])]],split='dev')

add('base-digits',
    'Encode nonnegative integer `number` in integer `base` from 2 to 36 using lowercase digits 0-9a-z. Return "0" for zero. No prefix or leading zeroes.',
    '''
    def repair(d):
        n,b=d['number'],d['base']; digits='0123456789abcdefghijklmnopqrstuvwxyz'; out=[]
        if n==0: return '0'
        while n: n,r=divmod(n,b); out.append(digits[r])
        return ''.join(reversed(out))
    ''',
    '''
    def repair(d):
        alphabet='0123456789abcdefghijklmnopqrstuvwxyz'
        def encode(n,b):
            if n<b: return alphabet[n]
            return encode(n//b,b)+alphabet[n%b]
        return encode(d['number'],d['base'])
    ''',
    [('reverse-digits',"''.join(reversed(out))","''.join(out)"),('uppercase-letters',"digits='0123456789abcdefghijklmnopqrstuvwxyz'","digits='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'")],
    [{'number':n,'base':b} for n,b in [(6,2),(12,10),(35,36),(255,16),(0,2),(1,2),(12345,7)]],split='dev')

# Manually calculated first-case anchors, independent of either implementation.
# The builder checks these before constructing expected hidden outputs.
ANCHOR_EXPECTED = {
    'case-preserving-replacement':'DOG dog',
    'common-indentation':['','a','  b'],
    'natural-sort':['f2','f10'],
    'coordinate-transpose':[[1,3],[2,'_']],
    'sparse-vector-dot':20,
    'polynomial-product':[1,2,1],
    'range-difference':[[0,3],[5,10]],
    'directory-size-fold':{'':3,'a':3,'a/b':3},
    'cartesian-page':{'rows':[[1,'b'],[1,'c'],[2,'a']],'total':6,'next_offset':4},
    'nested-record-projection':[{'a.b':0}],
    'run-length-roundtrip':{'runs':[['a',1],['A',1]],'decoded':''},
    'histogram-rebin':[0,1],
    'queue-drain':{'remaining':[1],'outputs':[[]]},
    'circular-rotation':{'rotated':[3,1,2],'original_indices':[2,0,1]},
    'weighted-choice-grid':['b'],
    'prefix-restoration':{'__error__':'ValueError'},
    'record-join':[
        {'left':{'id':1},'right':{'id':1,'v':'a'}},
        {'left':{'id':1},'right':{'id':1,'v':'b'}}],
    'trie-completion':['a','az','abcd'],
    'relative-path-stack':'../../a',
    'delimiter-split':['a','b|c'],
    'rational-format':'-1/2',
    'adjacent-pair-reduction':'aA',
    'zero-fill-grid':[[0,2],[0,0]],
    'percent-rank':[0,0,1],
    'word-initials':['AL'],
    'matrix-diagonals':[[1],[2,3],[4]],
    'indexed-selection':[2],
    'base-digits':'110',
}

# A million-row logical product with a two-row high-offset request. This
# validates indexing beyond tiny examples; resource efficiency is unmeasured.
RECIPES['cartesian-page']['inputs'].append({'axes':[list(range(10)) for _ in range(6)], 'offset':999998, 'limit':2})
