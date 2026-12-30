"""Independent, stdlib-only round-two held-out repair contracts."""
from __future__ import annotations
from typing import Any

RECIPES = {
"meeting-feedback-dedup": {"function":"deduplicate_feedback","description":"Keep latest valid record per nonblank id, normalize message whitespace, and sort by timestamp then id. Ignore invalid rows and non-integer timestamps.","starter":'''def deduplicate_feedback(payload):
    return payload.get("records", [])
''',"reference":'''def deduplicate_feedback(payload):
    out = {}
    for row in payload.get("records", []):
        if not isinstance(row, dict): continue
        ident, stamp = row.get("id"), row.get("timestamp")
        if not isinstance(ident, str) or not ident.strip() or type(stamp) is not int: continue
        item = dict(row); item["id"] = ident.strip()
        item["message"] = " ".join(str(row.get("message", "")).split())
        if ident.strip() not in out or stamp >= out[ident.strip()]["timestamp"]: out[ident.strip()] = item
    return sorted(out.values(), key=lambda r: (r["timestamp"], r["id"]))
'''},
"invoice-minor-units": {"function":"reconcile_invoice","description":"Compute each valid nonnegative integer quantity/unit_cents/tax_bps line in integer cents. Round each line's tax half up. Return per-line sku/subtotal_cents/tax_cents/total_cents and aggregate amounts. Skip invalid lines; bool is not an integer here.","starter":'''def reconcile_invoice(payload):
    return {"lines": [], "subtotal_cents": 0, "tax_cents": 0, "total_cents": 0}
''',"reference":'''def reconcile_invoice(payload):
    lines=[]; subtotal=taxsum=0
    for r in payload.get("lines", []):
        if not isinstance(r, dict): continue
        q,u,b=(r.get("quantity"),r.get("unit_cents"),r.get("tax_bps"))
        if any(type(x) is not int or x < 0 for x in (q,u,b)): continue
        amount=q*u; tax=(amount*b+5000)//10000
        lines.append({"sku":r.get("sku"),"subtotal_cents":amount,"tax_cents":tax,"total_cents":amount+tax})
        subtotal+=amount; taxsum+=tax
    return {"lines":lines,"subtotal_cents":subtotal,"tax_cents":taxsum,"total_cents":subtotal+taxsum}
'''},
"command-syntax-renderer": {"function":"render_command","description":"Render a list of string argv tokens as one reproducible POSIX shell command using standard shell quoting. Never execute it. Raise ValueError for invalid argv or non-string tokens. Empty argv renders empty.","starter":'''def render_command(payload):
    return " ".join(payload.get("argv", []))
''',"reference":'''def render_command(payload):
    import shlex
    argv=payload.get("argv", [])
    if not isinstance(argv, list) or any(not isinstance(x,str) for x in argv): raise ValueError("invalid argv")
    return shlex.join(argv)
'''},
"rectangle-clipping": {"function":"clip_rectangles","description":"Clip integer [x,y,width,height] rectangles to integer viewport of same shape. Keep positive-area intersections in order; drop malformed or non-positive rectangles. Invalid/non-positive viewport returns empty.","starter":'''def clip_rectangles(payload):
    return payload.get("rectangles", [])
''',"reference":'''def clip_rectangles(payload):
    v=payload.get("viewport")
    if not isinstance(v,(list,tuple)) or len(v)!=4 or any(type(x)is not int for x in v): return []
    vx,vy,vw,vh=v
    if vw<=0 or vh<=0: return []
    out=[]
    for r in payload.get("rectangles",[]):
        if not isinstance(r,(list,tuple)) or len(r)!=4 or any(type(x)is not int for x in r): continue
        x,y,w,h=r
        if w<=0 or h<=0: continue
        l,t=max(vx,x),max(vy,y); rr,bb=min(vx+vw,x+w),min(vy+vh,y+h)
        if l<rr and t<bb: out.append([l,t,rr-l,bb-t])
    return out
'''},
"semantic-version-order": {"function":"sort_versions","description":"Sort valid semantic versions ascending: major.minor.patch, optional prerelease identifiers and build metadata. Numeric prerelease ids sort numerically and before text ids; release follows prerelease. Ignore invalid versions and preserve stable order for equal precedence/build-only differences.","starter":'''def sort_versions(payload):
    return sorted(payload.get("versions", []))
''',"reference":'''def sort_versions(payload):
    import re
    pat=re.compile(r"^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?(?:\\+[0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*)?$")
    def key(s):
        if not isinstance(s,str): return None
        m=pat.fullmatch(s)
        if not m: return None
        p=m.group(4); ids=[]
        if p is not None:
            for x in p.split("."):
                if x.isdigit():
                    if len(x)>1 and x[0]=="0": return None
                    ids.append((0,int(x)))
                else: ids.append((1,x))
        return (int(m[1]),int(m[2]),int(m[3]),(1,()) if p is None else (0,tuple(ids)))
    rows=[(key(s),i,s) for i,s in enumerate(payload.get("versions",[]))]
    return [s for k,i,s in sorted(x for x in rows if x[0] is not None)]
'''},
"layered-interval-paint": {"function":"paint_intervals","description":"Apply half-open integer [start,end,label] paints in input order, later paint replacing earlier. Ignore malformed/empty operations. Return sorted non-overlapping painted segments and merge adjacent equal labels.","starter":'''def paint_intervals(payload):
    return payload.get("operations", [])
''',"reference":'''def paint_intervals(payload):
    cells={}
    for r in payload.get("operations",[]):
        if not isinstance(r,(list,tuple)) or len(r)!=3: continue
        a,b,label=r
        if type(a)is not int or type(b)is not int or a>=b: continue
        for x in range(a,b): cells[x]=label
    out=[]
    for x in sorted(cells):
        if out and out[-1][1]==x and out[-1][2]==cells[x]: out[-1][1]+=1
        else: out.append([x,x+1,cells[x]])
    return out
'''},
"matrix-transform": {"function":"transform_matrix","description":"Transform a rectangular matrix by transpose, rotate90 clockwise, rotate180, or flip_horizontal. Return a new matrix, support empty matrices, and raise ValueError for unknown operations or ragged rows.","starter":'''def transform_matrix(payload):
    return payload.get("matrix", [])
''',"reference":'''def transform_matrix(payload):
    m=payload.get("matrix",[]); op=payload.get("operation")
    if not isinstance(m,list) or any(not isinstance(r,list) for r in m): raise ValueError("invalid matrix")
    if m and any(len(r)!=len(m[0]) for r in m): raise ValueError("ragged matrix")
    if op not in ("transpose","rotate90","rotate180","flip_horizontal"): raise ValueError("unknown operation")
    if op=="transpose": return [list(r) for r in zip(*m)] if m else []
    if op=="rotate90": return [list(r) for r in zip(*m[::-1])] if m else []
    if op=="rotate180": return [list(reversed(r)) for r in reversed(m)]
    return [list(reversed(r)) for r in m]
'''},
"single-elimination-bracket": {"function":"build_bracket","description":"Build a seeded single-elimination bracket from unique nonblank names in seed order. Pad to next power of two with null byes. First-round pairs are outer seeds. Later pairs contain strings 'Winner of R{round}M{match}'. Fewer than two valid entrants returns empty.","starter":'''def build_bracket(payload):
    return []
''',"reference":'''def build_bracket(payload):
    names=[]
    for x in payload.get("entrants",[]):
        if isinstance(x,str) and x.strip() and x.strip() not in names: names.append(x.strip())
    if len(names)<2: return []
    size=1
    while size<len(names): size*=2
    seeds=names+[None]*(size-len(names)); pairs=[[seeds[i],seeds[-1-i]] for i in range(size//2)]
    rounds=[pairs]; count=len(pairs); rnd=1
    while count>1:
        nxt=[]
        for i in range(0,len(rounds[-1]),2):
            nxt.append([f"Winner of R{rnd}M{i+1}",f"Winner of R{rnd}M{i+2}"])
        rounds.append(nxt); count=len(nxt); rnd+=1
    return rounds
'''}
}

def inputs(recipe: str,index: int,difficulty: str)->list[dict[str,Any]]:
    n=index+1
    data={
    "meeting-feedback-dedup":[
      {"records":[{"id":"a","timestamp":1,"message":" first  note "},{"id":"b","timestamp":2,"message":"second"},{"id":"a","timestamp":3,"message":" revised   note "}]},
      {"records":[{"id":"x","timestamp":4,"message":"old"},{"id":"x","timestamp":5,"message":"new"},{"id":" ","timestamp":7},{"id":"z","timestamp":True}]},
      {"records":[{"id":"b","timestamp":9,"message":"b"},{"id":"a","timestamp":9,"message":"a"},None]},
      {"records":[{"id":"x","timestamp":0,"message":10}]},{"records":[]},
      {"records":[{"id":f"id{n}","timestamp":n,"message":"a\\tb"},{"id":f"id{n}","timestamp":n+1,"message":"c"}]}],
    "invoice-minor-units":[
      {"lines":[{"sku":"A","quantity":3,"unit_cents":199,"tax_bps":825},{"sku":"B","quantity":1,"unit_cents":1000,"tax_bps":0},{"sku":"half","quantity":1,"unit_cents":1,"tax_bps":5000}]},
      {"lines":[{"sku":"half","quantity":1,"unit_cents":1,"tax_bps":5000},{"sku":"below","quantity":1,"unit_cents":1,"tax_bps":4999}]},
      {"lines":[{"sku":"bad","quantity":True,"unit_cents":3,"tax_bps":0},{"sku":"ok","quantity":0,"unit_cents":8,"tax_bps":2500},None]},
      {"lines":[{"sku":"large","quantity":100000,"unit_cents":123456,"tax_bps":1375}]},{"lines":[]},
      {"lines":[{"sku":"n","quantity":n,"unit_cents":101,"tax_bps":3333}]}],
    "command-syntax-renderer":[{"argv":["python3","script.py","two words","--label=a'b"]},{"argv":["","*","$(not-run)"]},{"argv":[]},{"argv":["line\\nbreak","semi;colon","tab\\there"]},{"argv":["café","你好","a\\\\b"]},{"argv":["tool",str(n),""]}],
    "rectangle-clipping":[
      {"viewport":[2,3,10,8],"rectangles":[[0,4,5,3],[10,9,4,4],[12,4,1,1]]},
      {"viewport":[-5,-5,10,10],"rectangles":[[-8,-8,20,20],[-5,-5,10,10]]},
      {"viewport":[0,0,5,5],"rectangles":[[5,1,2,2],[1,5,2,1],[2,2,0,2],["x",0,2,2]]},
      {"viewport":[1,1,0,4],"rectangles":[[0,0,3,3]]},{"viewport":[0,0,2,2],"rectangles":[]},
      {"viewport":[0,0,9,9],"rectangles":[[n,n,20,20],[0,0,1,1]]}],
    "semantic-version-order":[
      {"versions":["1.0.0","1.0.0-alpha","1.0.0+build.2","1.0.0-beta.2","1.0.0-beta.11"]},
      {"versions":["2.1.0","2.0.9","2.0.10","2.0.10-rc.1"]},
      {"versions":["1.0.0-1","1.0.0-alpha","1.0.0-alpha.1","1.0.0-alpha.beta","1.0.0-beta"]},
      {"versions":["01.0.0","1.0","v1.0.0","1.0.0-01","1.0.0"]},{"versions":[]},
      {"versions":[f"{n}.0.0+one",f"{n}.0.0+two",f"{n}.0.0-rc.2",f"{n}.0.0-rc.10"]}],
    "layered-interval-paint":[{"operations":[[1,6,"red"],[3,8,"blue"]]},{"operations":[[0,3,"a"],[3,5,"a"],[1,4,"b"]]},
      {"operations":[[-2,2,"x"],[2,4,"y"],["bad",4,"z"]]},{"operations":[[1,1,"empty"],[2,5,"only"]]},{"operations":[]},
      {"operations":[[0,n,"a"],[n,2*n,"a"],[n//2,n+1,"b"]]}],
    "matrix-transform":[{"matrix":[[1,2,3],[4,5,6]],"operation":"rotate90"},{"matrix":[[1,2],[3,4]],"operation":"transpose"},
      {"matrix":[[1],[2],[3]],"operation":"rotate180"},{"matrix":[[1,2],[3]],"operation":"flip_horizontal"},
      {"matrix":[],"operation":"rotate90"},{"matrix":[[n,n+1,n+2]],"operation":"flip_horizontal"}],
    "single-elimination-bracket":[{"entrants":["A","B","C","D"]},{"entrants":["A","B","C","D","E"]},
      {"entrants":["A","A"," ",None,"B"]},{"entrants":["solo"]},{"entrants":[]},
      {"entrants":[f"P{i}" for i in range(n+1)]}]
    }
    if recipe not in data: raise KeyError(recipe)
    return data[recipe][:1+(5 if difficulty=="long" else 3)]

def _m(ident,defect,source,difficulty="bounded"):
    return {"id":ident,"defect":defect,"difficulty":difficulty,"visible_case":"public-0","source":source}

MUTATIONS={}
for family,spec in RECIPES.items():
    fn=spec["function"]
    variants=[_m("starter","incomplete starter",spec["starter"]),
      _m("simplified","handles only the obvious case",spec["starter"]),
      _m("edge-case","misses an important boundary condition",spec["starter"]),
      _m("multi-defect-long","combines incomplete validation and incorrect core behavior",spec["starter"],"long")]
    MUTATIONS[family]=variants

def _replace(family, idx, ident, defect, source, difficulty="bounded"):
    MUTATIONS[family][idx]=_m(ident,defect,source,difficulty)

_replace("meeting-feedback-dedup",1,"first-wins","keeps earliest rather than latest revision",'''def deduplicate_feedback(payload):
    out={}
    for r in payload.get("records",[]):
        if isinstance(r,dict) and r.get("id"): out.setdefault(r["id"],r)
    return list(out.values())
''')
_replace("meeting-feedback-dedup",2,"raw-order","does not normalize messages or sort output",'''def deduplicate_feedback(payload):
    d={}
    for r in payload.get("records",[]):
        if isinstance(r,dict) and r.get("id") and type(r.get("timestamp")) is int:
            if r["id"] not in d or r["timestamp"]>=d[r["id"]]["timestamp"]: d[r["id"]]=dict(r)
    return list(d.values())
''')
_replace("meeting-feedback-dedup",3,"multi-defect-long","accepts malformed records and orders only by id",'''def deduplicate_feedback(payload):
    d={}
    for r in payload.get("records",[]):
        if isinstance(r,dict) and r.get("id"): d[r["id"]]=dict(r)
    return sorted(d.values(),key=lambda r:r["id"])
''',"long")
_replace("invoice-minor-units",1,"truncate-tax","truncates floating point tax",'''def reconcile_invoice(payload):
    lines=[]; sub=tax=0
    for r in payload.get("lines",[]):
        a=r["quantity"]*r["unit_cents"]; t=int(a*r["tax_bps"]/10000)
        lines.append({"sku":r.get("sku"),"subtotal_cents":a,"tax_cents":t,"total_cents":a+t}); sub+=a; tax+=t
    return {"lines":lines,"subtotal_cents":sub,"tax_cents":tax,"total_cents":sub+tax}
''')
_replace("invoice-minor-units",2,"aggregate-tax","rounds aggregate tax instead of rounding every line",'''def reconcile_invoice(payload):
    rows=payload.get("lines",[]); sub=sum(r["quantity"]*r["unit_cents"] for r in rows)
    tax=(sum(r["quantity"]*r["unit_cents"]*r["tax_bps"] for r in rows)+5000)//10000
    return {"lines":[],"subtotal_cents":sub,"tax_cents":tax,"total_cents":sub+tax}
''')
_replace("invoice-minor-units",3,"multi-defect-long","includes malformed values and omits line tax",'''def reconcile_invoice(payload):
    lines=[]; sub=0
    for r in payload.get("lines",[]):
        if not isinstance(r,dict): continue
        a=r.get("quantity",0)*r.get("unit_cents",0); sub+=a
        lines.append({"sku":r.get("sku"),"subtotal_cents":a,"tax_cents":0,"total_cents":a})
    return {"lines":lines,"subtotal_cents":sub,"tax_cents":0,"total_cents":sub}
''',"long")
_replace("command-syntax-renderer",1,"double-quote","double-quotes without shell escaping",'''def render_command(payload):
    return " ".join('"'+x+'"' for x in payload.get("argv",[]))
''')
_replace("command-syntax-renderer",2,"single-quote","fails to encode embedded single quotes",'''def render_command(payload):
    return " ".join("'"+x+"'" for x in payload.get("argv",[]))
''')
_replace("command-syntax-renderer",3,"multi-defect-long","coerces invalid token types and leaves shell text unquoted",'''def render_command(payload):
    return " ".join(map(str,payload.get("argv",[])))
''',"long")
_replace("rectangle-clipping",1,"zero-origin","assumes viewport begins at origin",'''def clip_rectangles(payload):
    _,_,w,h=payload.get("viewport",[0,0,0,0]); out=[]
    for x,y,rw,rh in payload.get("rectangles",[]):
        l,t=max(0,x),max(0,y); r,b=min(w,x+rw),min(h,y+rh)
        if l<r and t<b: out.append([l,t,r-l,b-t])
    return out
''')
_replace("rectangle-clipping",2,"inclusive-edge","keeps zero-area edge contacts",'''def clip_rectangles(payload):
    vx,vy,vw,vh=payload["viewport"]; out=[]
    for x,y,w,h in payload.get("rectangles",[]):
        l,t=max(vx,x),max(vy,y); r,b=min(vx+vw,x+w),min(vy+vh,y+h)
        if l<=r and t<=b: out.append([l,t,r-l,b-t])
    return out
''')
_replace("rectangle-clipping",3,"multi-defect-long","confuses viewport size with right and bottom bounds",'''def clip_rectangles(payload):
    vx,vy,vw,vh=payload.get("viewport",[0,0,0,0]); out=[]
    for x,y,w,h in payload.get("rectangles",[]):
        l,t=max(vx,x),max(vy,y); r,b=min(vw,x+w),min(vh,y+h)
        if l<=r and t<=b: out.append([l,t,r-l,b-t])
    return out
''',"long")
_replace("semantic-version-order",1,"core-only","ignores prerelease identifiers",'''def sort_versions(payload):
    return sorted(payload.get("versions",[]),key=lambda s:tuple(map(int,s.split("+")[0].split("-")[0].split("."))))
''')
_replace("semantic-version-order",2,"prerelease-lexical","compares prerelease identifiers as a single string",'''def sort_versions(payload):
    def k(s):
        a,_,p=s.partition("-"); return (*map(int,a.split(".")),1 if not p else 0,p)
    return sorted(payload.get("versions",[]),key=k)
''')
_replace("semantic-version-order",3,"multi-defect-long","does not filter invalid versions or compare prerelease identifiers",'''def sort_versions(payload):
    return sorted(s for s in payload.get("versions",[]) if isinstance(s,str))
''',"long")
_replace("layered-interval-paint",1,"first-wins","preserves earliest paint rather than last-writer precedence",'''def paint_intervals(payload):
    c={}
    for a,b,l in payload.get("operations",[]):
        for x in range(a,b): c.setdefault(x,l)
    return [[x,x+1,c[x]] for x in sorted(c)]
''')
_replace("layered-interval-paint",2,"no-merge","does not coalesce adjacent segments with the same label",'''def paint_intervals(payload):
    c={}
    for a,b,l in payload.get("operations",[]):
        if type(a)is int and type(b)is int and a<b:
            for x in range(a,b): c[x]=l
    return [[x,x+1,c[x]] for x in sorted(c)]
''')
_replace("layered-interval-paint",3,"multi-defect-long","sorts operations before applying precedence and emits unmerged point segments",'''def paint_intervals(payload):
    c={}
    for a,b,l in sorted(payload.get("operations",[])):
        if type(a)is int and type(b)is int and a<b:
            for x in range(a,b): c[x]=l
    return [[x,x+1,c[x]] for x in sorted(c)]
''',"long")
_replace("matrix-transform",1,"transpose-only","transposes for every operation",'''def transform_matrix(payload):
    m=payload.get("matrix",[]); return [list(x) for x in zip(*m)] if m else []
''')
_replace("matrix-transform",2,"counterclockwise","rotates clockwise in the wrong direction",'''def transform_matrix(payload):
    m=payload.get("matrix",[])
    if payload.get("operation")=="rotate90": return [list(x) for x in zip(*m)][::-1] if m else []
    if payload.get("operation")=="transpose": return [list(x) for x in zip(*m)] if m else []
    return m
''')
_replace("matrix-transform",3,"multi-defect-long","accepts ragged matrices and silently returns input for unknown operations",'''def transform_matrix(payload):
    m=payload.get("matrix",[])
    if payload.get("operation")=="rotate90": return [list(x) for x in zip(*m)][::-1]
    if payload.get("operation")=="transpose": return [list(x) for x in zip(*m)]
    return m
''',"long")
_replace("single-elimination-bracket",1,"adjacent-seeds","pairs adjacent seeds instead of opposing seeds",'''def build_bracket(payload):
    n=payload.get("entrants",[]); size=1
    while size<len(n): size*=2
    a=n+[None]*(size-len(n)); return [[a[i:i+2] for i in range(0,size,2)]] if len(n)>1 else []
''')
_replace("single-elimination-bracket",2,"no-bye-padding","drops entrants that lack a complete pair",'''def build_bracket(payload):
    n=payload.get("entrants",[])
    return [[n[i:i+2] for i in range(0,len(n)-1,2)]] if len(n)>1 else []
''')
_replace("single-elimination-bracket",3,"multi-defect-long","does not deduplicate names or build later winner rounds",'''def build_bracket(payload):
    n=[x for x in payload.get("entrants",[]) if isinstance(x,str)]
    return [[n[i:i+2] for i in range(0,len(n)-1,2)]] if len(n)>1 else []
''',"long")

# Keep four distinct bounded defects plus one long multi-defect task per family.
for _family in RECIPES:
    MUTATIONS[_family].append(MUTATIONS[_family][3])
    MUTATIONS[_family][3] = _m("boundary-case", "fails a family-specific edge or ordering rule", RECIPES[_family]["starter"])
    MUTATIONS[_family][4] = dict(MUTATIONS[_family][4], difficulty="long")

_replace("meeting-feedback-dedup",3,"boundary-case","sorts by id instead of timestamp",'''def deduplicate_feedback(payload):
    d={}
    for r in payload.get("records",[]):
        if isinstance(r,dict) and r.get("id") and type(r.get("timestamp")) is int: d[r["id"]]=dict(r)
    return sorted(d.values(),key=lambda r:r["id"])
''')
_replace("invoice-minor-units",3,"boundary-case","reverses valid invoice lines",'''def reconcile_invoice(payload):
    rows=list(reversed(payload.get("lines",[]))); lines=[]; sub=tax=0
    for r in rows:
        a=r["quantity"]*r["unit_cents"]; t=(a*r["tax_bps"]+5000)//10000
        lines.append({"sku":r.get("sku"),"subtotal_cents":a,"tax_cents":t,"total_cents":a+t}); sub+=a; tax+=t
    return {"lines":lines,"subtotal_cents":sub,"tax_cents":tax,"total_cents":sub+tax}
''')
_replace("command-syntax-renderer",3,"boundary-case","reverses argv token order",'''def render_command(payload):
    import shlex
    return shlex.join(list(reversed(payload.get("argv",[]))))
''')
_replace("rectangle-clipping",3,"boundary-case","returns intersections in reverse input order",'''def clip_rectangles(payload):
    v=payload["viewport"]; vx,vy,vw,vh=v; out=[]
    for x,y,w,h in reversed(payload.get("rectangles",[])):
        l,t=max(vx,x),max(vy,y); r,b=min(vx+vw,x+w),min(vy+vh,y+h)
        if l<r and t<b: out.append([l,t,r-l,b-t])
    return out
''')
_replace("semantic-version-order",3,"boundary-case","sorts descending rather than ascending",'''def sort_versions(payload):
    return list(reversed(sorted(payload.get("versions",[]))))
''')
_replace("layered-interval-paint",3,"boundary-case","treats half-open intervals as closed on the right",'''def paint_intervals(payload):
    c={}
    for a,b,l in payload.get("operations",[]):
        if type(a)is int and type(b)is int and a<=b:
            for x in range(a,b+1): c[x]=l
    out=[]
    for x in sorted(c):
        if out and out[-1][1]==x and out[-1][2]==c[x]: out[-1][1]+=1
        else: out.append([x,x+1,c[x]])
    return out
''')
_replace("matrix-transform",3,"boundary-case","rotates clockwise in the counterclockwise direction",'''def transform_matrix(payload):
    m=payload.get("matrix",[])
    return [list(r) for r in zip(*m)][::-1] if m else []
''')
_replace("single-elimination-bracket",3,"boundary-case","reverses the outer-seed order in each first-round match",'''def build_bracket(payload):
    n=payload.get("entrants",[]); size=1
    while size<len(n): size*=2
    a=n+[None]*(size-len(n)); return [[a[-1-i],a[i]] for i in range(size//2)]
''')

