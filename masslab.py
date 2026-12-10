"""CPU mass-coupling solver, strict byte records, and a scalar metric learner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import tempfile

ROOT = Path(__file__).resolve().parent


def solve(cost, a, b, epsilon=0.5, limit=2000, tolerance=1e-10):
    n, m = len(a), len(b)
    if not n or not m or len(cost) != n or any(len(row) != m for row in cost):
        raise ValueError("incompatible matrix")
    if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid iteration settings")
    values = [float(v) for row in cost for v in row]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite cost")
    array = lambda items: (ct.c_double * len(items))(*items)
    native = ct.CDLL(os.environ.get("MASSLAB_LIB", str(ROOT / "build/libmass.dylib"))).balance
    ptr = ct.POINTER(ct.c_double)
    native.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_double, ct.c_int,
                       ct.c_double, ptr, ptr, ptr, ptr]
    native.restype = ct.c_int
    p, f, g, residual = array([0.] * (n*m)), array([0.]*n), array([0.]*m), ct.c_double()
    count = native(n, m, array(values), array(a), array(b), epsilon, limit, tolerance,
                   p, f, g, ct.byref(residual))
    if count < 0:
        raise ValueError("invalid or unrepresentable transport problem")
    plan = [list(p[i*m:(i+1)*m]) for i in range(n)]
    value = math.fsum(p[k]*values[k] + epsilon*p[k]*(math.log(p[k])-1)
                      for k in range(n*m) if p[k] > 0)
    return dict(plan=plan, value=value, source_potential=list(f), target_potential=list(g),
                converged=count > 0, iterations=count or limit, residual=residual.value)


def solve_partial(cost, a, b, mass, epsilon=0.5, limit=2000, tolerance=1e-10):
    """Partially match ``mass`` of the available source/target material.

    ``a`` and ``b`` are per-point upper bounds (their original identities), and
    ``mass`` is the total matched mass. A plan that leaves mass on either side
    keeps it unmatched instead of renormalising: no virtual point is added, so
    matched edges alone carry the cost and the entropic term. Returns the
    coupling, both leftovers, the full objective, the total, potentials and
    convergence; unconverged results are diagnostic only.
    """
    n, m = len(a), len(b)
    if not n or not m or len(cost) != n or any(len(row) != m for row in cost):
        raise ValueError("incompatible matrix")
    if type(limit) is not int or limit < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid iteration settings")
    if type(mass) not in (int, float) or not math.isfinite(mass) or mass < 0:
        raise ValueError("mass must be finite and nonnegative")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in a+b):
        raise ValueError("capacities must be positive and finite")
    values = [float(v) for row in cost for v in row]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("nonfinite cost")
    source_total, target_total = math.fsum(a), math.fsum(b)
    top = min(source_total, target_total)
    if mass > top * (1 + 1e-12):
        raise ValueError("mass exceeds available capacity")
    array = lambda items: (ct.c_double * len(items))(*items)
    empty_plan = [[0.] * m for _ in range(n)]
    if mass == 0:
        leftover = dict(source=[float(v) for v in a], target=[float(v) for v in b])
        return dict(plan=empty_plan, leftover=leftover, matched=0., value=0.,
                    source_potential=[0.] * n, target_potential=[0.] * m,
                    converged=True, iterations=0, residual=0., saturated=0,
                    matched_fraction=0.)
    native = ct.CDLL(os.environ.get("MASSLAB_LIB", str(ROOT / "build/libmass.dylib"))).partial_transport
    ptr = ct.POINTER(ct.c_double)
    native.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr, ct.c_double, ct.c_double,
                       ct.c_int, ct.c_double, ptr, ptr, ptr, ptr, ct.POINTER(ct.c_int), ptr]
    native.restype = ct.c_int
    p, f, g = array([0.] * (n*m)), array([0.]*n), array([0.]*m)
    matched, saturated, residual = ct.c_double(), ct.c_int(), ct.c_double()
    count = native(n, m, array(values), array(a), array(b), float(mass), epsilon, limit,
                   tolerance, p, f, g, ct.byref(matched), ct.byref(saturated),
                   ct.byref(residual))
    if count < 0:
        raise ValueError("invalid or unrepresentable transport problem")
    plan = [list(p[i*m:(i+1)*m]) for i in range(n)]
    rows = [math.fsum(row) for row in plan]
    cols = [math.fsum(plan[i][j] for i in range(n)) for j in range(m)]
    value = math.fsum(p[k]*values[k] + epsilon*p[k]*(math.log(p[k])-1)
                      for k in range(n*m) if p[k] > 0)
    leftover = dict(source=[a[i] - rows[i] for i in range(n)],
                    target=[b[j] - cols[j] for j in range(m)])
    return dict(plan=plan, leftover=leftover, matched=matched.value, value=value,
                source_potential=list(f), target_potential=list(g),
                converged=count > 0, iterations=count or limit,
                residual=residual.value, saturated=saturated.value,
                matched_fraction=matched.value / top)


def _object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key " + key)
        obj[key] = value
    return obj


def validate(obj):
    if not isinstance(obj, dict) or set(obj) - {"mass"} != {"id", "x", "y", "a", "b", "epsilon"}:
        raise ValueError("record fields must be id,x,y,a,b,epsilon[,mass]")
    if not isinstance(obj["id"], str) or not obj["id"]:
        raise ValueError("id must be a nonempty string")
    x, y = obj["x"], obj["y"]
    if not isinstance(x, list) or not isinstance(y, list) or not x or not y:
        raise ValueError("empty embedding set")
    width = len(x[0]) if isinstance(x[0], list) else 0
    if width < 1 or any(not isinstance(row,list) or len(row)!=width for row in x+y):
        raise ValueError("embedding shape")
    numbers = [v for row in x+y for v in row]
    for key, count in (("a",len(x)), ("b",len(y))):
        if not isinstance(obj[key], list) or len(obj[key]) != count:
            raise ValueError("mass shape")
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in obj[key]):
            raise ValueError("mass must be positive finite")
    numbers += obj["a"] + obj["b"] + [obj["epsilon"]]
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in numbers):
        raise ValueError("values must be finite numbers")
    if obj["epsilon"]<=0:
        raise ValueError("unequal total mass or epsilon")
    source, target = math.fsum(obj["a"]), math.fsum(obj["b"])
    top = min(source, target)
    if not math.isfinite(source) or not math.isfinite(target) or top <= 0:
        raise ValueError("unrepresentable total mass")
    if "mass" in obj:
        mass = obj["mass"]
        if type(mass) not in (int,float) or not math.isfinite(mass) or mass < 0:
            raise ValueError("mass must be finite and nonnegative")
        if mass > top * (1 + 1e-12):
            raise ValueError("mass exceeds available capacity")
    return obj


class Reader:
    def __init__(self, limit=4*1024*1024):
        self.buffer=bytearray()
        self.offset=0
        self.limit=limit
        self.failed=False

    def feed(self, data, final=False):
        if self.failed:
            raise ValueError("reader already failed")
        self.buffer.extend(data)
        result=[]
        try:
            while b"\n" in self.buffer:
                end=self.buffer.index(10)
                if end>self.limit:
                    raise ValueError("record too large")
                raw=bytes(self.buffer[:end])
                del self.buffer[:end+1]
                here=self.offset
                self.offset+=end+1
                if raw.strip():
                    try:
                        result.append(validate(json.loads(raw.decode("utf-8"),object_pairs_hook=_object)))
                    except (ValueError,UnicodeError) as error:
                        raise ValueError("byte %d: %s"%(here,error)) from error
            if len(self.buffer)>self.limit:
                raise ValueError("record too large")
            if final and self.buffer:
                raise ValueError("truncated record at byte %d"%self.offset)
        except Exception:
            self.failed=True
            raise
        return result


def records(path, chunk=4096):
    parser=Reader()
    with open(path,"rb") as source:
        while True:
            data=source.read(chunk)
            if not data:
                yield from parser.feed(b"",final=True)
                return
            yield from parser.feed(data)


def distances(obj):
    return [[math.fsum((v-w)**2 for v,w in zip(x,y)) for y in obj["y"]] for x in obj["x"]]


def evaluate(obj, theta=0.0):
    data = validate(obj)
    distance=distances(data)
    scale=math.exp(theta)
    source, target = math.fsum(data["a"]), math.fsum(data["b"])
    top = min(source, target)
    mass = data["mass"] if "mass" in data else top
    result=solve_partial([[scale*v for v in row] for row in distance],data["a"],data["b"],mass,data["epsilon"])
    result["gradient"]=math.fsum(scale*d*p for dr,pr in zip(distance,result["plan"]) for d,p in zip(dr,pr))
    result["id"]=data["id"]
    result["theta"]=theta
    result["mass"]=mass
    result["capacity"]=dict(source=source,target=target,available=top)
    return result


def contribution(args):
    return evaluate(*args)


def step(model, batch, workers=1, rate=0.01):
    if not batch or len({r["id"] for r in batch})!=len(batch):
        raise ValueError("empty batch or duplicate identity")
    args=[(validate(row),model["theta"]) for row in batch]
    if workers==1:
        outcomes=list(map(contribution,args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcomes=list(pool.map(contribution,args))
    if not all(row["converged"] for row in outcomes):
        raise ValueError("unconverged batch")
    mass=math.fsum(math.fsum(row["a"]) for row in batch)
    gradient=math.fsum(row["gradient"] for row in outcomes)/mass
    velocity=0.8*model["velocity"]+gradient
    theta=model["theta"]-rate*velocity
    if not all(math.isfinite(v) for v in (velocity,theta)):
        raise ValueError("nonfinite update")
    return dict(theta=theta,velocity=velocity,iteration=model["iteration"]+1)


def save(model,path):
    path=Path(path)
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temp=Path(handle.name)
        try:
            json.dump(model,handle,allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def fixture(n=16,m=12,seed=18,mass=None):
    rng=random.Random(seed)
    row=dict(id="case-"+str(seed),x=[[rng.random(),rng.random()] for _ in range(n)],
             y=[[rng.random(),rng.random()] for _ in range(m)],
             a=[1/n]*n,b=[1/m]*m,epsilon=0.3)
    if mass is not None:
        row["mass"]=mass
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fixture","solve","train","report"])
    parser.add_argument("path",nargs="?")
    parser.add_argument("--chunk",type=int,default=4096)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--model")
    parser.add_argument("--save")
    parser.add_argument("--mass",type=float)
    args=parser.parse_args()
    if args.chunk<1 or args.workers<1:
        parser.error("chunk and workers must be positive")
    if args.command=="fixture":
        print(json.dumps(fixture(mass=args.mass),ensure_ascii=False))
        return
    model=json.loads(Path(args.model).read_text()) if args.model else dict(theta=0.,velocity=0.,iteration=0)
    batch=list(records(args.path,args.chunk))
    if args.command=="train":
        result=step(model,batch,args.workers)
        if args.save: save(result,args.save)
    else:
        outcomes=[evaluate(row,model["theta"]) for row in batch]
        result=outcomes if args.command=="solve" else dict(records=len(outcomes),
              unconverged=sum(not row["converged"] for row in outcomes),
              mean_cost=math.fsum(row["value"] for row in outcomes)/len(outcomes) if outcomes else None,
              maximum_residual=max((row["residual"] for row in outcomes),default=0.))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
