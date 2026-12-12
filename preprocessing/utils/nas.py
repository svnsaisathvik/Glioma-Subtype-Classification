"""SMB access to the lab NAS (faster than SFTP on this network).

Every operation reconnects and retries with back-off, because Wi-Fi drops and the NAS
occasionally rejects logins for a few minutes (seen as STATUS_LOGON_FAILURE / 0 credits).
"""
import errno
import logging
import os
import time

import smbclient
from smbprotocol.exceptions import SMBException, SMBOSError

log = logging.getLogger(__name__)
RETRY_WAITS = [15, 30, 60, 120, 300, 600]  # seconds; ~19 min in total before giving up


class NAS:
    def __init__(self, cfg):
        self.host = cfg["host"]
        self.user = cfg["username"]
        self.pw = os.environ.get(cfg["password_env"])
        if not self.pw:
            raise RuntimeError(f"set the {cfg['password_env']} environment variable to the NAS password")
        self._connect()
        self.root = rf"\\{self.host}\{cfg['share']}"

    def _connect(self):
        smbclient.register_session(self.host, username=self.user, password=self.pw)

    def _reconnect(self):
        try:
            smbclient.reset_connection_cache()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._connect()
        except Exception as e:  # noqa: BLE001
            log.warning(f"reconnect failed: {type(e).__name__}")

    def _retry(self, what, fn):
        for i, wait in enumerate(RETRY_WAITS + [None]):
            try:
                return fn()
            except (OSError, SMBException) as e:
                if wait is None:
                    raise
                log.warning(f"NAS {what} failed ({type(e).__name__}: {str(e)[:80]}); retry {i + 1} in {wait}s")
                time.sleep(wait)
                # only reset the shared connection for connection/auth problems; resetting it for a
                # file-level error (e.g. sharing violation) would kill the other thread's transfer
                if not isinstance(e, SMBOSError) or getattr(e, "ntstatus", None) == 0xC000006D:
                    self._reconnect()

    def path(self, *parts):
        return "\\".join([self.root] + [p.replace("/", "\\") for p in parts])

    def listdir_sizes(self, rel):
        return self._retry("list", lambda: {e.name: e.stat().st_size
                                            for e in smbclient.scandir(self.path(rel)) if e.is_file()})

    def exists(self, rel):
        def f():
            try:
                smbclient.stat(self.path(rel))
                return True
            except OSError as e:  # smbclient raises SMBOSError(ENOENT), not FileNotFoundError
                if e.errno == errno.ENOENT:
                    return False
                raise
        return self._retry("stat", f)

    def makedirs(self, rel):
        self._retry("mkdir", lambda: smbclient.makedirs(self.path(rel), exist_ok=True))

    def download(self, rel, local, chunk=8 << 20):
        """Copy a NAS file to local disk via a .part file. Returns MB/s."""
        tmp = local + ".part"

        def f():
            t0 = time.time()
            with smbclient.open_file(self.path(rel), mode="rb", buffering=0, share_access="r") as src, open(tmp, "wb") as dst:
                while True:
                    b = src.read(chunk)
                    if not b:
                        break
                    dst.write(b)
            os.replace(tmp, local)
            return os.path.getsize(local) / 1024 ** 2 / max(time.time() - t0, 1e-6)
        return self._retry(f"download {os.path.basename(rel)[:23]}", f)

    def upload(self, local, rel, chunk=8 << 20):
        """Copy a local file to the NAS; writes to .part then renames so readers never see partial files."""
        dst_path = self.path(rel)
        # unique temp name: a .part left locked by a dead session can't block the new upload
        tmp = f"{dst_path}.{os.getpid()}-{int(time.time())}.part"

        def f():
            with open(local, "rb") as src, smbclient.open_file(tmp, mode="wb") as dst:
                while True:
                    b = src.read(chunk)
                    if not b:
                        break
                    dst.write(b)
            try:
                smbclient.remove(dst_path)
            except OSError as e:
                if e.errno != errno.ENOENT:
                    raise
            smbclient.rename(tmp, dst_path)
        self._retry(f"upload {os.path.basename(rel)}", f)
