"""Production-only GPU flock descriptor handling across the process tree."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat

GPU_LOCK = Path(__file__).resolve().parents[1] / "host-logs" / "local-controller" / "controller.lock"


def verify_gpu_lease(fd, path=GPU_LOCK):
    """Confirm this descriptor is for the controller lock, and owns it."""
    if type(fd) is not int or fd < 3:
        raise ValueError("Invalid inherited GPU lease descriptor")
    actual = os.fstat(fd)
    expected = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(actual.st_mode) or not stat.S_ISREG(expected.st_mode) or (
        actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError("Inherited descriptor is not the local controller lock")
    # flock is attached to the open file description. Calling LOCK_EX_NB via
    # an inherited descriptor leaves its shared lease in force. A different
    # descriptor opened on a locked file cannot acquire it.
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


@contextmanager
def gpu_lease(inherited=None, path=GPU_LOCK):
    if inherited is not None:
        yield verify_gpu_lease(inherited, path)
        return
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        yield verify_gpu_lease(fd, path)
    finally:
        # No LOCK_UN: child/worker holds another reference to this same
        # open file description even if the launcher is killed.
        os.close(fd)
