"""Private, byte-bounded storage for single-image SVE1 projections."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import stat
import struct
import sys
from pathlib import Path


BLOCK_SIZE = 1 << 20
HEADER = struct.Struct("<5i")
MAGIC = 0x31455653
CHECKSUM_SIZE = hashlib.sha256().digest_size
ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.projection")
FORMAT = "image-sve1-sha256-v1"
# Change this when the Python image preprocessing semantics change.
PREPROCESSING = "normalize-image-v1"
PROJECTION_ENV = ("GGML_", "MTMD_", "LLAMA_", "OMP_", "CUDA_", "NVIDIA_", "HIP_", "ROCM_", "ROCR_", "HSA_",
                  "GPU_DEVICE_ORDINAL", "LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_", "MAYA_VISION_", "STRATA_VISION_",
                  "TINTERO_VISION_")


def file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def projection_identity(args, env, engine_model, check_cancel):
    """Fingerprint the program and GGUF contents once per encoder start."""
    exe = shutil.which(args[0], path=env.get("PATH", os.defpath))
    if exe is None:
        raise OSError("cannot locate the vision encoder executable")
    stamps, digests = {}, {}

    def digest(path, fast_large=False):
        path = Path(path).absolute()
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise OSError("a vision asset is not a regular file")
        stamp = file_stamp(before)
        cache_key = (stamp, fast_large)
        if cache_key not in digests:
            value = hashlib.sha256()
            with path.open("rb") as file:
                if fast_large and before.st_size > (256 << 20):
                    # Large GGUF model files (e.g. 16-24 GiB): hash size + full header/metadata (4 MiB) + tail (4 MiB)
                    # instead of reading 16+ GiB from disk on every server boot (~5 ms vs ~12 s).
                    edge = 4 << 20
                    value.update(f"fast-gguf-v1:{before.st_size}:".encode())
                    value.update(file.read(edge))
                    check_cancel()
                    file.seek(before.st_size - edge)
                    value.update(file.read(edge))
                else:
                    while block := file.read(BLOCK_SIZE):
                        check_cancel()
                        value.update(block)
                if stamp != file_stamp(os.fstat(file.fileno())):
                    raise OSError("a vision asset changed while it was being read")
            digests[cache_key] = value.hexdigest()
        if stamps.setdefault(path, stamp) != stamp:
            raise OSError("a vision asset changed while it was being read")
        return digests[cache_key]

    def model_digests(path):
        path = Path(path)
        split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", path.name)
        if not split:
            return [digest(path, fast_large=True)]
        prefix, total = split.groups()
        return [digest(path.with_name(f"{prefix}-{i:05d}-of-{total}.gguf"), fast_large=True) for i in range(1, int(total) + 1)]

    identity = {
        "format": FORMAT,
        "preprocessing": PREPROCESSING,
        "encoder": digest(exe),
        "projector": digest(args[2]),
        "vision_model": model_digests(args[4]),
        "engine_model": model_digests(engine_model or args[4]),
        "options": args[5:],
        "runtime": [platform.node(), sys.platform, platform.release(), platform.machine(), sys.byteorder],
        "env": {name: value for name, value in env.items() if name.startswith(PROJECTION_ENV)},
    }
    if os.name == "nt":
        identity["dll_search_path"] = env.get("PATH")
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).digest(), stamps


def image_key(identity, original, normalized):
    original_digest = hashlib.sha256(original).digest()
    normalized_digest = original_digest if normalized is original else hashlib.sha256(normalized).digest()
    return hashlib.sha256(identity + original_digest + normalized_digest).hexdigest()


def _private_windows_directory(path):
    import ctypes as ct
    from ctypes import wintypes as wt

    class SecurityAttributes(ct.Structure):
        _fields_ = [("length", wt.DWORD), ("descriptor", ct.c_void_p), ("inherit", wt.BOOL)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    security = ct.WinDLL("advapi32", use_last_error=True)
    # Owner and SYSTEM have access. Child files inherit these entries.
    private_entries = "(A;OICI;FA;;;SY)(A;OICI;FA;;;OW)"
    private_acl = "D:P" + private_entries
    descriptor = ct.c_void_p()
    if not security.ConvertStringSecurityDescriptorToSecurityDescriptorW(private_acl, 1, ct.byref(descriptor), None):
        raise ct.WinError(ct.get_last_error())
    try:
        attributes = SecurityAttributes(ct.sizeof(SecurityAttributes), descriptor.value, False)
        if not kernel.CreateDirectoryW(str(path), ct.byref(attributes)) and ct.get_last_error() != 183:
            raise ct.WinError(ct.get_last_error())
    finally:
        kernel.LocalFree(descriptor)

    dacl = 4  # DACL_SECURITY_INFORMATION
    size = wt.DWORD()
    security.GetFileSecurityW(str(path), dacl, None, 0, ct.byref(size))
    if not size.value:
        raise ct.WinError(ct.get_last_error())
    buffer = ct.create_string_buffer(size.value)
    if not security.GetFileSecurityW(str(path), dacl, buffer, len(buffer), ct.byref(size)):
        raise ct.WinError(ct.get_last_error())
    acl = ct.c_wchar_p()
    if not security.ConvertSecurityDescriptorToStringSecurityDescriptorW(buffer, 1, dacl, ct.byref(acl), None):
        raise ct.WinError(ct.get_last_error())
    try:
        if acl.value not in (private_acl, "D:PAI" + private_entries):
            raise PermissionError("vision.cache.directory must have a private access control list")
    finally:
        kernel.LocalFree(acl)


class ProjectionCache:
    @classmethod
    def from_config(cls, config):
        if config is None:
            return None
        if not isinstance(config, dict):
            raise ValueError("vision.cache must be an object")
        limit = config.get("max_bytes")
        if type(limit) is not int or limit < 0:
            raise ValueError("vision.cache.max_bytes must be a non-negative integer")
        if limit == 0:
            return None
        directory = config.get("directory")
        if not isinstance(directory, str) or not directory.strip():
            raise ValueError("vision.cache.directory must be a private directory path")
        return cls(Path(directory).expanduser().absolute(), limit)

    def __init__(self, directory: Path, limit: int):
        self.directory, self.limit = directory, limit
        if os.name == "nt":
            _private_windows_directory(directory)
        else:
            directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400
                or (os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            raise PermissionError("vision.cache.directory must be owned by this user and private")
        self.pending = directory / ".projection.tmp"
        with contextlib.suppress(BlockingIOError), self._locked():
            self._trim()

    @contextlib.contextmanager
    def _locked(self):
        # A contended cache never holds up a request. The OS releases the lock on process exit.
        flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        lock_path = self.directory / ".projection.lock"
        if lock_path.is_symlink():
            raise OSError("the vision cache lock is a symlink")
        fd = os.open(lock_path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError("the vision cache lock is not a regular file")
            if os.name == "nt":
                import msvcrt

                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except PermissionError as exc:
                    raise BlockingIOError from exc
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        finally:
            os.close(fd)

    def _trim(self, reserve=0):
        self.pending.unlink(missing_ok=True)
        entries = []
        for path in self.directory.iterdir():
            if ENTRY_NAME.fullmatch(path.name):
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size <= HEADER.size + CHECKSUM_SIZE:
                    path.unlink()
                else:
                    entries.append((info.st_mtime_ns, path, info.st_size))
        remaining = sum(size for _, _, size in entries) + reserve
        if remaining > self.limit:
            for _, path, size in sorted(entries):
                path.unlink()
                remaining -= size
                if remaining <= self.limit:
                    break

    @staticmethod
    def _tokens(header, size, width):
        if len(header) != HEADER.size:
            return None
        magic, tokens, nx, ny, embedding = HEADER.unpack(header)
        if (magic == MAGIC and tokens > 0 and nx > 0 and ny > 0 and nx * ny == tokens
                and embedding == width and width > 0 and size == HEADER.size + tokens * embedding * 4):
            return tokens
        return None

    @staticmethod
    def _copy(source, target, key, header, size, check_cancel):
        digest = hashlib.sha256(bytes.fromhex(key) + header)
        target.write(header)
        remaining = size - len(header)
        while remaining:
            check_cancel()
            block = source.read(min(remaining, BLOCK_SIZE))
            if not block:
                raise EOFError("truncated vision projection")
            target.write(block)
            digest.update(block)
            remaining -= len(block)
        check_cancel()
        return digest.digest()

    def restore(self, key, out, width, check_cancel):
        """Copy a validated projection into the server's own working directory."""
        path = self.directory / f"{key}.projection"
        restored = False
        try:
            with self._locked():
                self.pending.unlink(missing_ok=True)
                info = path.lstat()
                size = info.st_size - CHECKSUM_SIZE
                if stat.S_ISREG(info.st_mode) and info.st_size <= self.limit:
                    with path.open("rb") as source:
                        header = source.read(HEADER.size)
                        tokens = self._tokens(header, size, width)
                        if tokens is not None:
                            try:
                                with out.open("wb") as target:
                                    digest = self._copy(source, target, key, header, size, check_cancel)
                            except EOFError:
                                pass
                            else:
                                if hmac.compare_digest(digest, source.read(CHECKSUM_SIZE)):
                                    with contextlib.suppress(OSError):
                                        os.utime(path, None)
                                    restored = True
                                    return tokens
                path.unlink()
        except OSError:
            pass
        finally:
            if not restored:
                out.unlink(missing_ok=True)
        return None

    def store(self, key, out, tokens, width, check_cancel):
        path = self.directory / f"{key}.projection"
        try:
            with out.open("rb") as source:
                size = os.fstat(source.fileno()).st_size
                header = source.read(HEADER.size)
                entry_size = size + CHECKSUM_SIZE
                if entry_size > self.limit or self._tokens(header, size, width) != tokens:
                    return
                with self._locked():
                    check_cancel()
                    path.unlink(missing_ok=True)
                    self._trim(reserve=entry_size)
                    try:
                        fd = os.open(self.pending, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
                                     0o600)
                        with os.fdopen(fd, "wb") as target:
                            target.write(self._copy(source, target, key, header, size, check_cancel))
                            target.flush()
                            os.fsync(target.fileno())
                        check_cancel()
                        os.replace(self.pending, path)
                    finally:
                        self.pending.unlink(missing_ok=True)
        except (OSError, EOFError):
            pass
