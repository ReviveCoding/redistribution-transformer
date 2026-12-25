"""Cache compiled kernels and fitted trees by input digest."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("-std=c++17", "-O3", "-DDIRECT_CONTROL", "-ffp-contract=off", "-shared", "-fPIC")


def directory(kind):
    default = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rdt-v01"
    path = Path(os.environ.get("RDT_CACHE_DIR", default)).expanduser().absolute()
    for folder in (path, path / kind):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        stat = folder.stat()
        if folder.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o022:
            raise PermissionError(f"Expected a private cache owned by this user: {folder}")
    return path / kind


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def locked(target):
    import fcntl

    # Closing the file releases the lock even if the build fails.
    with target.with_suffix(".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def intact(path, key):
    try:
        return (
            not path.is_symlink()
            and path.is_file()
            and path.with_suffix(".sha256").read_text().strip() == key + " " + digest(path)
        )
    except (OSError, UnicodeError):
        return False


def publish(src, path, key):
    stamp = src.with_suffix(".sha256")
    stamp.write_text(key + " " + digest(src) + "\n")
    os.replace(src, path)
    os.replace(stamp, path.with_suffix(".sha256"))


def build_key(compiler, flags=FLAGS, root=ROOT):
    version = subprocess.check_output([compiler, "--version"])
    hasher = hashlib.sha256(version)
    executable = Path(compiler).resolve()
    hasher.update(
        repr(
            (str(executable), executable.stat().st_mtime_ns, flags, platform.machine(), sys.platform)).encode(
        )
    )
    for folder in (root / "native", root / "common/native"):
        for f in sorted(folder.iterdir()):
            if f.suffix in (".cpp", ".hpp", ".h"):
                hasher.update(str(f.relative_to(root)).encode())
                hasher.update(digest(f).encode())
    return hasher.hexdigest()


def build(temporary=None):
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ is required for the native path")
    key = build_key(compiler)

    def compile_to(path):
        subprocess.run([compiler, *FLAGS, str(ROOT / "native/all.cpp"), "-o", str(path)], check=True)

    try:
        folder = directory("native")
        out = folder / (key + ".so")
        with locked(out):
            if not intact(out, key):
                with TemporaryDirectory(dir=folder) as tmp:
                    library = Path(tmp) / "abc.so"
                    compile_to(library)
                    publish(library, out, key)
        return out
    except OSError as exc:
        if temporary is None:
            raise
        print(f"Native cache unavailable ({exc}), building temporarily", file=sys.stderr)
        out = Path(temporary) / "abc.so"
        compile_to(out)
        return out


if __name__ == "__main__":
    print(build(*sys.argv[1:]))
