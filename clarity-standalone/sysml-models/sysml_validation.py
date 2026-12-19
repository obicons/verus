"""The official SysML v2 validation, run whenever a DSTL companion is generated.

The OMG SysML v2 Pilot Implementation (release 2026-09, jupyter-sysml-kernel 0.63.0;
Eclipse Public License 2.0) checks parsing, name resolution, typing and the
language's validation rules. Its library (sysml.library/) and the compiled Validate.class
are part of the repository, in tools/sysml_validate/; the kernel jar is not. On first
use it is downloaded from the release address in pilot.json into pilot/, with the
release archive and the jar each checked against pilot.json's SHA-256 checksums. Java comes from the jdk4py package (requirements.txt).
A missing or failing validator is an error, never a skipped check."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parents[1] / 'tools' / 'sysml_validate'
LIBRARY = HERE / 'sysml.library'


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _jar():
    record = json.loads((HERE / 'pilot.json').read_text())
    jar = HERE / 'pilot' / record['jar']
    if not jar.is_file():
        jar.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='pilot-', dir=jar.parent) as temporary:
            archive = Path(temporary) / 'release.zip'
            print('Downloading the SysML v2 Pilot Implementation '+record['version']+' into tools/sysml_validate/pilot', flush=True)
            with urllib.request.urlopen(record['url'], timeout=300) as response, archive.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            if _digest(archive) != record['zip_sha256']:
                raise RuntimeError('SysML validator release archive does not match pilot.json')
            with zipfile.ZipFile(archive) as release:
                # copy the one jar member, without extracting paths
                members = [m for m in release.namelist() if Path(m).name == record['jar']]
                if len(members) != 1:
                    raise RuntimeError('SysML validator release has no single '+record['jar'])
                staged = Path(temporary) / record['jar']
                with release.open(members[0]) as source, staged.open('wb') as output:
                    shutil.copyfileobj(source, output)
            if _digest(staged) != record['jar_sha256']:
                raise RuntimeError('SysML validator jar does not match pilot.json')
            staged.replace(jar)
    if _digest(jar) != record['jar_sha256']:
        raise RuntimeError('SysML validator jar does not match pilot.json')
    return jar


def _java():
    try:
        import jdk4py
        return str(jdk4py.JAVA)
    except ImportError:
        found = shutil.which('java')
        if not found:
            raise RuntimeError('SysML validation needs Java: install requirements.txt (jdk4py)')
        return found


def validate(*files):
    """Validate the files in one engine (a DSTL companion after DSTL.sysml).
    Returns the validator's messages; raises when a file is invalid."""
    run = subprocess.run([_java(), '-cp', f'{_jar()}:{HERE}', 'Validate', str(LIBRARY), *map(str, files)],
                         capture_output=True, text=True)
    messages = [line for line in (run.stdout+run.stderr).splitlines() if line.strip()]
    if run.returncode != 0:
        # the validator's own errors; else (a crash, a kill) the exit status and the last lines that are not the JVM's
        # start-up warnings (sun.misc.Unsafe, log4j), which say nothing about the failure
        noise = ('WARNING: ', 'log4j:WARN')
        errors = [m for m in messages if ':ERROR:' in m] or [m for m in messages if not m.startswith(noise)][-8:]
        status = f'exit status {run.returncode}' + (' (killed by signal %d)' % -run.returncode if run.returncode < 0 else '')
        raise RuntimeError('SysML validation failed for '+', '.join(Path(f).name for f in files)+f' ({status}): '+'; '.join(errors))
    return messages
