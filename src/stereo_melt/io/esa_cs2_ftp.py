r"""FTP-over-TLS access to the ESA CryoSat science server.

``science-pds.cryosat.esa.int`` serves the same tree over HTTPS (behind an
EO Sign In OAuth flow, :mod:`stereo_melt.io.esa_cs2_https`) and over FTP. The
FTP side refuses cleartext sessions; it accepts explicit TLS (``FTP_TLS`` +
``PROT P``) with the same ``~/.netrc`` credentials. This client exists because
the OAuth flow can break server-side (2026-10-03: the IdP answers
``oauthErrorCode=invalid_callback``) while FTP keeps working.

Paths are relative to the server root, e.g.
``TEMPO_SWATH_POINT/2019/01/ANTICESHF`` (CryoTEMPO-EOLIS swath points) or
``TEMPO_POCA_Baseline-D/TEMPO_POCA_LI/2019/01/ANTARC`` (CryoTEMPO land-ice POCA).
"""
from __future__ import annotations

import ftplib
import netrc
import os
import threading
import time
from pathlib import Path

HOST = "science-pds.cryosat.esa.int"
_HTTPS_PREFIX = "Cry0Sat2_data/"     # the HTTPS front-end's path prefix; the FTP root has none


class EsaCryoSatFtpClient:
    r"""FTP-over-TLS sessions with reconnect-and-retry, one per thread.

    A drop-in for :class:`~stereo_melt.io.esa_cs2_https.EsaCryoSatHttpsClient`:
    :meth:`list_dir` returns the same ``{"name", "path", "is_dir"}`` dicts and
    :meth:`download` accepts their ``path`` (with or without the HTTPS
    front-end's ``Cry0Sat2_data/`` prefix). Each thread gets its own control
    connection, so one client can serve a thread pool. Downloads are atomic:
    they land in ``<name>.part`` and are renamed only once complete, so an
    interrupted fetch never leaves a truncated file a later run would mistake
    for a cached one.
    """

    def __init__(self, *, netrc_machine: str = HOST, timeout: int = 120, retries: int = 4) -> None:
        auth = netrc.netrc().authenticators(netrc_machine)
        if auth is None:
            raise RuntimeError(f"no ~/.netrc entry for {netrc_machine}")
        self._user, _, self._password = auth
        self._timeout = timeout
        self._retries = retries
        self._local = threading.local()

    def _connect(self) -> ftplib.FTP_TLS:
        ftp = getattr(self._local, "ftp", None)
        if ftp is None:
            ftp = ftplib.FTP_TLS(HOST, timeout=self._timeout)
            ftp.login(self._user, self._password)
            ftp.prot_p()
            self._local.ftp = ftp
        return ftp

    def _reset(self) -> None:
        ftp = getattr(self._local, "ftp", None)
        try:
            if ftp is not None:
                ftp.close()
        finally:
            self._local.ftp = None

    @staticmethod
    def _norm(remote_path: str) -> str:
        p = remote_path.strip("/")
        return p[len(_HTTPS_PREFIX):] if p.startswith(_HTTPS_PREFIX) else p

    def _with_retry(self, fn):
        last = None
        for attempt in range(self._retries):
            try:
                return fn(self._connect())
            except (ftplib.error_temp, OSError, EOFError) as exc:
                last = exc
                self._reset()
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"FTP operation failed after {self._retries} attempts: {last}")

    def list_names(self, remote_path: str) -> list[str]:
        r"""Entry names in ``remote_path`` (no ``.``/``..``); ``[]`` if it does not exist."""
        path = self._norm(remote_path)

        def op(ftp):
            try:
                names = ftp.nlst(f"/{path}")
            except ftplib.error_perm:
                return []
            return sorted(n.rsplit("/", 1)[-1] for n in names if n.rsplit("/", 1)[-1] not in (".", ".."))
        return self._with_retry(op)

    def list_dir(self, remote_path: str, **_ignored) -> list[dict]:
        r"""``[{"name", "path", "is_dir"}]`` like the HTTPS client (``is_dir`` unknown: None)."""
        path = self._norm(remote_path)
        return [{"name": n, "path": f"{path}/{n}", "is_dir": None} for n in self.list_names(path)]

    def download(self, remote_path: str, local_path: Path) -> int:
        r"""Fetch one file; returns bytes written. Skips (returns 0) when already cached."""
        local_path = Path(local_path)
        if local_path.exists() and local_path.stat().st_size > 0:
            return 0
        local_path.parent.mkdir(parents=True, exist_ok=True)
        part = local_path.with_suffix(local_path.suffix + ".part")

        path = self._norm(remote_path)

        def op(ftp):
            with open(part, "wb") as fh:
                ftp.retrbinary(f"RETR /{path}", fh.write)
            return part.stat().st_size

        n = self._with_retry(op)
        part.rename(local_path)
        return n

    def close(self) -> None:
        ftp = getattr(self._local, "ftp", None)
        if ftp is not None:
            try:
                ftp.quit()
            except Exception:  # noqa: BLE001 - closing a dead session is fine
                pass
            self._local.ftp = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def esa_client(timeout: int = 120):
    r"""The ESA CryoSat science-server client the caches should use.

    FTP-over-TLS by default: the HTTPS front-end's EO Sign In flow broke
    server-side on 2026-10-03 (``invalid_callback``) while FTP kept working.
    ``STEREO_MELT_ESA_TRANSPORT=https`` selects the HTTPS client again.
    """
    if os.environ.get("STEREO_MELT_ESA_TRANSPORT", "ftp").lower() == "https":
        from .esa_cs2_https import EsaCryoSatHttpsClient
        return EsaCryoSatHttpsClient(timeout=timeout)
    return EsaCryoSatFtpClient(timeout=timeout)
