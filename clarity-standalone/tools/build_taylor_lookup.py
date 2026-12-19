"""Rebuild this machine's native table evaluator (clarity/taylor_lookup/liblookup.so) and the file
hashes in clarity/taylor_lookup/manifest.json; with --regenerate-tables, first rebuild the safety
tables from the table inputs (clarity.taylor_lookup.prepare)."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
HERE=ROOT/'clarity/taylor_lookup'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--regenerate-tables',action='store_true');args=parser.parse_args()
    if args.regenerate_tables:   # a new manifest: the schema, the prepared tables and the file hashes below
        subprocess.run([sys.executable,'-m','clarity.taylor_lookup.prepare'],cwd=ROOT,check=True)
        manifest=dict(schema='clarity.first-order-action-lookups.v3',models=json.loads((HERE/'preparation.json').read_text())['models'])
    else:
        manifest=json.loads((HERE/'manifest.json').read_text())
    from clarity.taylor_lookup.common import build_native
    build_native(force=True)   # this machine's native evaluator (not recorded)
    # The table data the runtime checks: payload/ and inputs/.
    manifest['files']={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and p.relative_to(HERE).parts[0] in ('payload','inputs')}
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Built source-bound Taylor lookup libraries:',HERE)

if __name__=='__main__':main()
