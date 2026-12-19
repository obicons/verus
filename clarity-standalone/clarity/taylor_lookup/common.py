from pathlib import Path
import sys,hashlib,json,math
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction

HERE=Path(__file__).resolve().parent
from clarity.paths import ROOT as REPO
def bootstrap():
    for p in (REPO,REPO/'rl',REPO/'sysml-models'):
        if str(p) not in sys.path:sys.path.insert(0,str(p))
bootstrap()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
NATIVE_FLAGS=('-O3','-std=c++17','-ffp-contract=off','-fno-fast-math','-fPIC','-shared')
class build_lock:
    """One build of a native folder (build/<key>) at a time: an exclusive POSIX record lock (lockf) on
    build/.<key>.lock. A POSIX lock, not a BSD one: on a tree shared over NFS the clients' locks and
    the NFS server's own local locks are POSIX locks on the same file and exclude each other, while
    a local BSD lock does not see the clients'. Every builder checks the folder again under the lock,
    so a valid library is never removed or replaced while a concurrent process loads it."""
    def __init__(self,folder):self.path=Path(folder).parent/f'.{Path(folder).name}.lock'
    def __enter__(self):
        import fcntl
        self.path.parent.mkdir(exist_ok=True);self.file=open(self.path,'w');fcntl.lockf(self.file,fcntl.LOCK_EX);return self
    def __exit__(self,*exc):
        import fcntl
        fcntl.lockf(self.file,fcntl.LOCK_UN);self.file.close();return False


def build_native(force=False):
    """The native table evaluator for this machine (liblookup.so). A compiled library is specific
    to its platform, so it is not recorded: it is compiled from lookup.cpp and motor_source.h with
    NATIVE_FLAGS when missing, or when its record (liblookup.stamp; not a .json, so no source
    snapshot reads it) names other sources, flags, compiler or library."""
    import os,subprocess
    target,stamp=HERE/'liblookup.so',HERE/'liblookup.stamp'
    compiler=subprocess.run(['g++','--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    want=dict(sources={n:sha(HERE/n) for n in ('lookup.cpp','motor_source.h')},flags=list(NATIVE_FLAGS),compiler=compiler)
    if not force and target.exists() and stamp.exists() and json.loads(stamp.read_text())==dict(want,sha256=sha(target)):
        return target
    import shutil,tempfile
    with tempfile.TemporaryDirectory(prefix='.liblookup-',dir=HERE) as folder:
        # In a fresh folder under its own name (a macOS library records its file name), then moved
        # into place, so a concurrent build or load sees a whole file.
        for name in ('lookup.cpp','motor_source.h'):shutil.copyfile(HERE/name,Path(folder)/name)
        subprocess.run(['g++',*NATIVE_FLAGS,'lookup.cpp','-o','liblookup.so'],cwd=folder,check=True)
        os.replace(Path(folder)/'liblookup.so',target)
    record=HERE/f'.liblookup-{os.getpid()}.stamp';record.write_text(json.dumps(dict(want,sha256=sha(target)),indent=1)+'\n');os.replace(record,stamp)
    return target
def save(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def q(v):return v if isinstance(v,Q) else Q.from_float(v) if isinstance(v,float) else Q(v)
def inward(v,lower):
    v=q(v);f=float(v)
    if (lower and Q(f)<v) or (not lower and Q(f)>v):f=math.nextafter(f,math.inf if lower else -math.inf)
    return f

class Pair:
    def __init__(self,a,b=None):self.lo=q(a);self.hi=q(a if b is None else b);assert self.lo<=self.hi
    def __add__(self,o):
        o=pair(o);return Pair(self.lo+o.lo,self.hi+o.hi)
    __radd__=__add__
    def __neg__(self):return Pair(-self.hi,-self.lo)
    def __sub__(self,o):return self+-pair(o)
    def __mul__(self,o):
        o=pair(o);vs=[a*b for a in (self.lo,self.hi) for b in (o.lo,o.hi)];return Pair(min(vs),max(vs))
    __rmul__=__mul__
    def __truediv__(self,o):
        o=pair(o);assert not o.lo<=0<=o.hi;return self*Pair(1/o.hi,1/o.lo)
    def absmax(self):return max(abs(self.lo),abs(self.hi))
def pair(v):return v if isinstance(v,Pair) else Pair(v)
def dot(row,x):return sum((a*b for a,b in zip(row,x)),Q(0))
def mv(a,x):return [dot(row,x) for row in a]
def mm(a,b):return [[sum(a[i][k]*b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]
