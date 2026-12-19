"""Repository paths, and how a record names a file without the machine's own folders."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = 'CLARITY_RUN'   # the pipeline run folder; the stage runner sets it for every stage
RUN_PREFIX = '<run>/'


def shown(path):
    """A path for a record: relative to the repository, '<run>/...' inside the pipeline's run
    folder, else absolute (a file outside both, only in standalone use)."""
    p = Path(path).resolve()
    if p.is_relative_to(ROOT):
        return str(p.relative_to(ROOT))
    run = os.environ.get(RUN)
    if run and p.is_relative_to(Path(run).resolve()):
        rel = p.relative_to(Path(run).resolve())
        return RUN_PREFIX.rstrip('/') if rel == Path('.') else RUN_PREFIX+str(rel)
    return str(p)


def located(text):
    """The file a recorded path (shown) names, in this checkout and this run."""
    if text == RUN_PREFIX.rstrip('/') or text.startswith(RUN_PREFIX):
        if RUN not in os.environ:
            raise ValueError(f'{text} names a file of the pipeline run, but {RUN} is not set')
        return Path(os.environ[RUN]).resolve()/text[len(RUN_PREFIX):]   # '<run>' alone: the folder itself
    p = Path(text)
    return p if p.is_absolute() else ROOT/p


def shown_argv(argv):
    """A command line for a record: every absolute path in it shown()."""
    return [shown(a) if os.path.isabs(a) else a for a in argv]


def portable(value):
    """A record with every absolute path in it shown() (strings inside dicts, lists and tuples)."""
    if isinstance(value, dict):
        return {portable(k): portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    if isinstance(value, Path) or (isinstance(value, str) and os.path.isabs(value)):
        return shown(value)
    return value


def portable_text(text):
    """Text (a log, a <folder>.time file) with every absolute path inside the repository or the
    run folder shown(); other absolute paths (system programs) are kept."""
    import re
    run = os.environ.get(RUN)
    roots = sorted([(str(ROOT), '')]+([(str(Path(run).resolve()), RUN_PREFIX.rstrip('/'))] if run else []),
                   key=lambda r: len(r[0]), reverse=True)

    def relative(match):   # by the text, not resolved: a link keeps the name it was given
        s = match.group()
        for root, name in roots:
            if s == root:
                return name or '.'
            if s.startswith(root+'/'):
                return (name+'/' if name else '')+s[len(root)+1:]
        return s
    pattern = '|'.join(re.escape(r) for r, _ in roots)
    return re.sub(rf'(?:{pattern})(?![\w.-])(?:/[^\s"\'\],:;)]*)?', relative, text)   # a whole folder name, not a prefix of another


TEXT = ('.json', '.jsonl', '.md', '.csv', '.txt', '.log', '.time', '.cmd', '.smv', '.xml')


def record_copy(source, target):
    """Copy a file into the repository's records: text with its paths made portable; refuse a
    file that still names the machine's repository, run or home folder. Program logs (*.log) are
    run diagnostics, not records: they stay in the run folder (record_ignore)."""
    source, target = Path(source).resolve(), Path(target)
    if source.suffix not in TEXT:
        target.write_bytes(source.read_bytes()); return
    text = portable_text(source.read_text())
    run = os.environ.get(RUN)
    for root in [str(ROOT), str(Path.home())]+([str(Path(run).resolve())] if run else []):
        if root in text:
            raise ValueError(f'{source} still names the machine folder {root}')
    target.write_text(text)


def record_ignore(folder, names):
    """shutil.copytree(ignore=...): the program logs, which records do not keep."""
    return [n for n in names if n.endswith('.log')]
