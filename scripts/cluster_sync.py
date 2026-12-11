"""Hub & Spoke sync + verification for the 8-node workplace RTX 5060 Ti cluster.

Topology (home PC -> hub `work-pc-2` -> children `work-pc-3..9` over the workplace LAN):
  Stage A  home -> hub   : diff-only upload (zip for small files, scp for large files), SHA-256 verified on ingest.
  Stage B  hub  -> child : a detached, self-cleaning pure-Python HTTP server on the hub (TTL + idle timeout,
                           firewall rule scoped to the 7 child IPs + one ephemeral port); children pull with urllib.
  Stage C  verify        : SHA-256 manifest match, zero sealed files, identical environment fingerprint on all 8 nodes.

Hard rules (enforced in code, covered by tests/test_cluster_tools.py):
  * `work-pc` (SANJO-14 / 100.127.203.81 / 192.168.100.14) is FORBIDDEN: never contacted, never in a firewall rule.
  * Sealed evaluation files are never put into a manifest, never served, and must be absent on every node.
  * Remote commands are `.py` invocations with space-free paths; every remote output is ASCII JSON.

Node-side subcommands (`audit`, `ingest`, `hub-launch`, `hub-serve`, `hub-stop`, `pull`) use only the stdlib
(+ torch for the fingerprint) so this single file can be copied to a bare node and run there.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------------------------
# Cluster constants
# ---------------------------------------------------------------------------------------------
HUB_HOST = "work-pc-2"
HUB_LAN_IP = "192.168.100.15"
CHILD_NODES: list[tuple[str, str]] = [
    ("work-pc-3", "192.168.100.13"),
    ("work-pc-4", "192.168.100.16"),
    ("work-pc-5", "192.168.100.17"),
    ("work-pc-6", "192.168.100.9"),
    ("work-pc-7", "192.168.100.10"),
    ("work-pc-8", "192.168.100.11"),
    ("work-pc-9", "192.168.100.12"),
]
CHILD_IPS: list[str] = [ip for _, ip in CHILD_NODES]
ALL_NODES: list[str] = [HUB_HOST] + [h for h, _ in CHILD_NODES]
FORBIDDEN_HOSTS = frozenset({"work-pc", "sanjo-14", "100.127.203.81", "192.168.100.14"})
FORBIDDEN_IPS = frozenset({"100.127.203.81", "192.168.100.14"})

REMOTE_ROOT = "C:\\work\\PROTO_MIND"
REMOTE_ROOT_FWD = "C:/work/PROTO_MIND"
REMOTE_PY = REMOTE_ROOT + "\\.venv\\Scripts\\python.exe"
TMP_REL = ".cluster_tmp"
BOOT_NAME = "cluster_sync_boot.py"
FW_RULE_PREFIX = "ProtoMind_LAN_Sync_"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]


def validate_hosts(hosts: Iterable[str]) -> list[str]:
    """Reject forbidden hosts and anything that is not one of the 8 allowed nodes."""
    out: list[str] = []
    for h in hosts:
        key = str(h).strip().casefold()
        if key in FORBIDDEN_HOSTS or key in FORBIDDEN_IPS:
            raise ValueError(f"forbidden host: {h!r}")
        if key not in ALL_NODES:
            raise ValueError(f"unknown host (allowed: {ALL_NODES}): {h!r}")
        out.append(key)
    if len(set(out)) != len(out):
        raise ValueError("duplicate hosts")
    return out


def firewall_remote_addresses() -> list[str]:
    """The only remote addresses a hub firewall rule may ever name (the 7 child IPs)."""
    addrs = list(CHILD_IPS)
    if any(a in FORBIDDEN_IPS or "/" in a for a in addrs) or len(addrs) != 7:
        raise RuntimeError("firewall address list corrupted")
    return addrs


# ---------------------------------------------------------------------------------------------
# Sealed-path protection
# ---------------------------------------------------------------------------------------------
SEALED_EXACT = frozenset({
    "analysis/meta_eval_v1.json",
    "analysis/meta_eval_v1_alt.json",
    "data_jpn_v2/small_world_val3.jsonl",
    "scripts/make_meta_eval_v1.py",
    "scripts/make_meta_eval_v1_alt.py",
})
SEALED_BASENAMES = frozenset({"meta_eval_v1.json", "meta_eval_v1_alt.json", "small_world_val3.jsonl"})
SEALED_PREFIXES = ("analysis/thinking_gate/",)
_SEALED_BASENAME_RE = re.compile(r"^make_meta_eval_v1.*\.py$")


def norm_rel(rel: str) -> str:
    """Normalise a repo-relative path to POSIX form; reject absolute, drive-letter and `..` paths."""
    s = str(rel).replace("\\", "/")
    if s.startswith("/") or re.match(r"^[A-Za-z]:", s) or s.startswith("~"):
        raise ValueError(f"absolute path not allowed: {rel!r}")
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"path traversal / empty path not allowed: {rel!r}")
    return "/".join(parts)


def is_sealed_relpath(rel: str) -> bool:
    n = norm_rel(rel).casefold()
    parts = n.split("/")
    base = parts[-1]
    return (
        n in SEALED_EXACT
        or base in SEALED_BASENAMES
        or bool(_SEALED_BASENAME_RE.match(base))
        or any(n.startswith(p) for p in SEALED_PREFIXES)
        or "thinking_gate" in parts
    )


def validate_sync_path(root: Path, rel: str) -> str:
    """Return the normalised rel path or raise ValueError (sealed, traversal, symlink, outside root)."""
    n = norm_rel(rel)
    if is_sealed_relpath(n):
        raise ValueError(f"sealed path refused: {rel!r}")
    root_r = root.resolve()
    cur = root
    for part in n.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink refused: {rel!r}")
    try:
        resolved = (root / n).resolve()
        resolved.relative_to(root_r)
    except ValueError as e:
        raise ValueError(f"path escapes root: {rel!r}") from e
    if is_sealed_relpath(resolved.relative_to(root_r).as_posix()):
        raise ValueError(f"sealed path refused after resolve: {rel!r}")
    return n


# ---------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------
CODE_DIRS = ("models", "scripts", "analysis", "env", "env_graph", "baby_mind")
CODE_EXTS = (".py", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".toml")
EXPLICIT_DATA = (
    "analysis/meta_eval_v1_dev.json",
    "analysis/cma_eval_v75.json",
    "data_jpn_v2/small_world_train.jsonl",
    "data_jpn_v2/small_world_val.jsonl",
    "data_jpn_v2/small_world_val2.jsonl",
    "runs/meta_v1/dev_faithful_oracle_cache.json",
)
WEIGHT_DIRS = ("runs/stage8_pm_v7_2_s2c",)  # whole directory
WEIGHT_FILES = (
    "runs/morph/morph_paradigms.json",
    "runs/cross_matcher_v4_iter4/atomic_matcher.pt",
    "runs/cross_matcher_v4_iter5/atomic_matcher.pt",
    "runs/speech_realizer_v3e/speech_realizer.pt",
    "runs/reading_extractor_v4s_c3/ckpt_step_2799.pt",
    "runs/reading_extractor_v4u/ckpt_step_3069.pt",
)


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_head(root: Path) -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        return sha[:12] + ("+dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def git_listed_files(root: Path) -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard"], cwd=root, text=True, encoding="utf-8")
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def manifest_digest(files: dict[str, dict[str, Any]]) -> str:
    canon = json.dumps({k: [v["sha256"], v["size"]] for k, v in sorted(files.items())}, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canon.encode("ascii")).hexdigest()


def select_sync_paths(root: Path, listed: Iterable[str], extra_paths: Iterable[str] = ()) -> list[str]:
    """Pure path selection (no hashing): git-derived code + explicit data + weights + extras, sealed excluded."""
    chosen: set[str] = set()
    for raw in listed:
        try:
            n = norm_rel(raw)
        except ValueError:
            continue
        if is_sealed_relpath(n):
            continue
        top = n.split("/")[0]
        is_root_py = "/" not in n and n.endswith(".py")
        if is_root_py or (top in CODE_DIRS and n.endswith(CODE_EXTS)):
            if (root / n).is_file() and not (root / n).is_symlink():
                chosen.add(n)
    explicit: list[str] = []
    for p in EXPLICIT_DATA:
        if (root / p).exists():
            explicit.append(p)
    for d in WEIGHT_DIRS:
        base = root / d
        if not base.is_dir():
            raise FileNotFoundError(f"weight dir missing: {d}")
        for p in sorted(base.rglob("*")):
            if p.is_file():
                explicit.append(p.relative_to(root).as_posix())
    for p in WEIGHT_FILES:
        if not (root / p).is_file():
            raise FileNotFoundError(f"required weight missing: {p}")
        explicit.append(p)
    explicit.extend(extra_paths)
    for p in explicit:
        chosen.add(validate_sync_path(root, p))  # raises on sealed/traversal/symlink
    return sorted(chosen)


def build_sync_manifest(root: Path, extra_paths: Iterable[str] = (), cache_path: Path | None = None) -> dict[str, Any]:
    paths = select_sync_paths(root, git_listed_files(root), extra_paths)
    cache: dict[str, Any] = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            cache = {}
    files: dict[str, dict[str, Any]] = {}
    for rel in paths:
        p = root / rel
        st = p.stat()
        c = cache.get(rel)
        if c and c.get("size") == st.st_size and c.get("mtime_ns") == st.st_mtime_ns:
            sha = c["sha256"]
        else:
            sha = sha256_file(p)
        cache[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
        files[rel] = {"sha256": sha, "size": st.st_size}
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    bad = [r for r in files if is_sealed_relpath(r)]
    if bad:
        raise RuntimeError(f"sealed files in manifest: {bad}")
    return {
        "git_commit": git_head(root),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_files": len(files),
        "total_bytes": sum(v["size"] for v in files.values()),
        "manifest_sha256": manifest_digest(files),
        "files": files,
    }


# ---------------------------------------------------------------------------------------------
# Remote execution helpers (home side)
# ---------------------------------------------------------------------------------------------
def _decode(b: bytes | None) -> str:
    return (b or b"").decode("utf-8", errors="replace")


def run_ssh(host: str, remote_cmd: str, timeout: float = 600.0) -> tuple[int, str, str]:
    validate_hosts([host])
    p = subprocess.run(["ssh", "-n", "-T", *SSH_OPTS, host, remote_cmd], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=timeout)
    return p.returncode, _decode(p.stdout), _decode(p.stderr)


def scp_put(host: str, local: Path, remote_rel: str, timeout: float = 3600.0) -> None:
    """Copy `local` to `C:/work/PROTO_MIND/<remote_rel>` on `host` (cwd trick avoids `F:` being read as a host)."""
    validate_hosts([host])
    local = Path(local)
    dest = f"{host}:{REMOTE_ROOT_FWD}/{remote_rel}"
    p = subprocess.run(["scp", "-q", *SSH_OPTS, local.name, dest], cwd=str(local.parent), stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"scp to {host}:{remote_rel} failed rc={p.returncode}: {_decode(p.stderr)[:400]}")


def scp_get(host: str, remote_rel: str, local: Path, timeout: float = 600.0) -> None:
    validate_hosts([host])
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    src = f"{host}:{REMOTE_ROOT_FWD}/{remote_rel}"
    p = subprocess.run(["scp", "-q", *SSH_OPTS, src, local.name], cwd=str(local.parent), stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"scp from {host}:{remote_rel} failed rc={p.returncode}: {_decode(p.stderr)[:400]}")


def parse_result(stdout: str) -> dict[str, Any]:
    for ln in reversed(stdout.splitlines()):
        if ln.startswith("RESULT_JSON:"):
            return json.loads(ln[len("RESULT_JSON:"):])
    raise RuntimeError(f"no RESULT_JSON in remote output: {stdout[-400:]!r}")


def remote_sync_cmd(sub: str, *args: str) -> str:
    boot = f"{REMOTE_ROOT}\\{TMP_REL}\\{BOOT_NAME}"
    return " ".join([REMOTE_PY, "-X", "utf8", boot, sub, "--root", REMOTE_ROOT, *args])


def remote_call(host: str, sub: str, *args: str, timeout: float = 900.0) -> dict[str, Any]:
    rc, out, err = run_ssh(host, remote_sync_cmd(sub, *args), timeout=timeout)
    try:
        res = parse_result(out)
    except RuntimeError as e:
        raise RuntimeError(f"{host} {sub} rc={rc}: {e} stderr={err[-300:]!r}") from e
    res["_rc"] = rc
    return res


def ensure_remote_dirs(host: str) -> None:
    cmd = f"New-Item -ItemType Directory -Force {REMOTE_ROOT}\\{TMP_REL}\\up | Out-Null"
    rc, _, err = run_ssh(host, cmd, timeout=60)
    if rc != 0:
        raise RuntimeError(f"{host}: mkdir failed rc={rc}: {err[-300:]}")


def push_boot_and_manifest(host: str, manifest_path: Path) -> None:
    ensure_remote_dirs(host)
    scp_put(host, Path(__file__).resolve(), f"{TMP_REL}/{BOOT_NAME}")
    scp_put(host, manifest_path, f"{TMP_REL}/manifest.json")


# ---------------------------------------------------------------------------------------------
# Node-side: audit (hash / sealed scan / fingerprint)
# ---------------------------------------------------------------------------------------------
def emit(obj: dict[str, Any]) -> None:
    print("RESULT_JSON:" + json.dumps(obj, ensure_ascii=True, separators=(",", ":")), flush=True)


def audit_files(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    missing: list[str] = []
    mismatched: list[str] = []
    ok = 0
    for rel, meta in sorted(manifest["files"].items()):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        if p.stat().st_size != meta["size"] or sha256_file(p) != meta["sha256"]:
            mismatched.append(rel)
            continue
        ok += 1
    return {"total": len(manifest["files"]), "matched": ok, "missing": missing, "mismatched": mismatched}


def scan_sealed(root: Path) -> list[str]:
    found: list[str] = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".venv", "__pycache__", ".git")]
        for fn in fns:
            rel = (Path(dp) / fn).relative_to(root).as_posix()
            try:
                if is_sealed_relpath(rel):
                    found.append(rel)
            except ValueError:
                continue
    return sorted(found)


def env_fingerprint(manifest_sha: str = "", git_commit: str = "") -> dict[str, Any]:
    fp: dict[str, Any] = {"python": sys.version.split()[0], "manifest_sha256": manifest_sha, "git_commit": git_commit}
    try:
        import torch

        fp.update({
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        })
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            fp["free_vram_mb"] = round(free / 2**20)
            fp["total_vram_mb"] = round(total / 2**20)
    except Exception as e:  # noqa: BLE001
        fp["torch_error"] = repr(e)[:200]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=20
        )
        fp["driver"] = out.strip().splitlines()[0].strip()
    except Exception as e:  # noqa: BLE001
        fp["driver"] = f"error:{type(e).__name__}"
    return fp


FP_COMPARE_KEYS = ("python", "torch", "cuda", "cuda_available", "gpu", "driver", "tf32_matmul", "tf32_cudnn",
                   "manifest_sha256", "git_commit")


def fingerprints_consistent(fps: dict[str, dict[str, Any]]) -> tuple[bool, dict[str, list[str]]]:
    diffs: dict[str, list[str]] = {}
    vals = list(fps.values())
    for k in FP_COMPARE_KEYS:
        distinct = {json.dumps(v.get(k), sort_keys=True) for v in vals}
        if len(distinct) > 1:
            diffs[k] = sorted(distinct)
    return (not diffs), diffs


def cmd_audit(a: argparse.Namespace) -> None:
    root = Path(a.root)
    manifest = json.loads(Path(a.manifest or root / TMP_REL / "manifest.json").read_text(encoding="utf-8"))
    res = audit_files(root, manifest)
    res["manifest_sha256"] = manifest["manifest_sha256"]
    if a.sealed_scan:
        res["sealed_found"] = scan_sealed(root)
    if a.fingerprint:
        res["fingerprint"] = env_fingerprint(manifest["manifest_sha256"], manifest.get("git_commit", ""))
        res["hostname"] = socket.gethostname()
    emit(res)


# ---------------------------------------------------------------------------------------------
# Node-side: ingest uploaded files (hub)
# ---------------------------------------------------------------------------------------------
def cmd_ingest(a: argparse.Namespace) -> None:
    root = Path(a.root)
    tmp = root / TMP_REL
    manifest = json.loads((tmp / "manifest.json").read_text(encoding="utf-8"))
    need = json.loads((tmp / "up" / "need.json").read_text(encoding="utf-8"))
    n_ok = 0
    errors: list[str] = []
    zpath = tmp / "up" / "small.zip"
    zf = zipfile.ZipFile(zpath) if zpath.exists() else None
    try:
        for rel, src in need.items():
            if is_sealed_relpath(rel) or rel not in manifest["files"]:
                errors.append(f"refused:{rel}")
                continue
            dest = root / norm_rel(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + f".tmp.{uuid.uuid4().hex[:8]}")
            try:
                if src == "zip":
                    with zf.open(rel) as fi, open(part, "wb") as fo:  # type: ignore[union-attr]
                        while True:
                            b = fi.read(4 * 1024 * 1024)
                            if not b:
                                break
                            fo.write(b)
                else:
                    os.replace(tmp / "up" / src, part)
                if sha256_file(part) != manifest["files"][rel]["sha256"]:
                    errors.append(f"sha_mismatch:{rel}")
                    part.unlink(missing_ok=True)
                    continue
                os.replace(part, dest)
                n_ok += 1
            except Exception as e:  # noqa: BLE001
                errors.append(f"{rel}:{type(e).__name__}:{e}")
                part.unlink(missing_ok=True)
    finally:
        if zf is not None:
            zf.close()
    for p in (tmp / "up").glob("*"):
        try:
            p.unlink()
        except OSError:
            pass
    emit({"ingested": n_ok, "errors": errors})


# ---------------------------------------------------------------------------------------------
# Node-side: hub HTTP server (detached, self-cleaning)
# ---------------------------------------------------------------------------------------------
def _ps(cmd: str, timeout: float = 60.0) -> tuple[int, str]:
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd],
                       capture_output=True, timeout=timeout)
    return p.returncode, _decode(p.stdout) + _decode(p.stderr)


def fw_remove_stale() -> None:
    _ps(f"Get-NetFirewallRule -DisplayName '{FW_RULE_PREFIX}*' -ErrorAction SilentlyContinue | Remove-NetFirewallRule")


def fw_add(rule: str, bind_ip: str, port: int, remote_ips: list[str]) -> None:
    if any(ip in FORBIDDEN_IPS or "/" in ip for ip in remote_ips):
        raise RuntimeError("refusing firewall rule with forbidden/range address")
    addr = ",".join(f"'{ip}'" for ip in remote_ips)
    rc, out = _ps(
        f"New-NetFirewallRule -DisplayName '{rule}' -Direction Inbound -Action Allow -Protocol TCP "
        f"-LocalPort {port} -LocalAddress {bind_ip} -RemoteAddress @({addr}) -Profile Any | Out-Null"
    )
    if rc != 0:
        raise RuntimeError(f"firewall rule creation failed: {out[-300:]}")


def fw_count() -> int:
    rc, out = _ps(f"(Get-NetFirewallRule -DisplayName '{FW_RULE_PREFIX}*' -ErrorAction SilentlyContinue | Measure-Object).Count")
    try:
        return int(out.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return -1


def cmd_hub_serve(a: argparse.Namespace) -> None:
    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    root = Path(cfg["root"])
    manifest = json.loads(Path(cfg["manifest_path"]).read_text(encoding="utf-8"))
    token = cfg["token"]
    allowed = set(cfg["allowed_client_ips"])
    if allowed & FORBIDDEN_IPS or len(allowed) != 7:
        raise SystemExit("bad allowed_client_ips")
    ready_path = Path(cfg["ready_path"])
    state = {"last": time.time(), "start": time.time()}
    rule = ""
    server: ThreadingHTTPServer | None = None

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:  # silence
            return

        def _deny(self, code: int) -> None:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authed(self, allow_local: bool = False) -> bool:
            ip = self.client_address[0]
            ok_ip = ip in allowed or (allow_local and ip in ("127.0.0.1", cfg["bind_ip"]))
            tok = self.headers.get("X-ProtoMind-Token", "")
            return ok_ip and hmac.compare_digest(tok, token)

        def do_GET(self) -> None:  # noqa: N802
            if not self._authed():
                return self._deny(403)
            state["last"] = time.time()
            u = urllib.parse.urlparse(self.path)
            if u.path == "/manifest":
                body = json.dumps(manifest, ensure_ascii=True).encode("ascii")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if u.path == "/file":
                rel = urllib.parse.parse_qs(u.query).get("p", [""])[0]
                if rel not in manifest["files"] or is_sealed_relpath(rel):
                    return self._deny(404)
                fp = root / norm_rel(rel)
                if not fp.is_file():
                    return self._deny(404)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(fp.stat().st_size))
                self.end_headers()
                with open(fp, "rb") as f:
                    while True:
                        b = f.read(1024 * 1024)
                        if not b:
                            break
                        self.wfile.write(b)
                        state["last"] = time.time()
                return
            self._deny(404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/shutdown" and self._authed(allow_local=True):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                threading.Thread(target=lambda: server.shutdown(), daemon=True).start()  # type: ignore[union-attr]
                return
            self._deny(403)

    try:
        fw_remove_stale()
        server = ThreadingHTTPServer((cfg["bind_ip"], 0), H)
        server.daemon_threads = True
        port = server.server_address[1]
        rule = f"{FW_RULE_PREFIX}{port}"
        fw_add(rule, cfg["bind_ip"], port, sorted(allowed))

        def watchdog() -> None:
            while True:
                time.sleep(2.0)
                now = time.time()
                if now - state["start"] > cfg["ttl_seconds"] or now - state["last"] > cfg["idle_seconds"]:
                    server.shutdown()  # type: ignore[union-attr]
                    return

        threading.Thread(target=watchdog, daemon=True).start()
        ready_path.write_text(json.dumps({"port": port, "pid": os.getpid(), "rule": rule}), encoding="utf-8")
        server.serve_forever(poll_interval=0.5)
    finally:
        try:
            if rule:
                _ps(f"Get-NetFirewallRule -DisplayName '{rule}' -ErrorAction SilentlyContinue | Remove-NetFirewallRule")
            fw_remove_stale()
        finally:
            for p in (ready_path, cfg_path):
                try:
                    p.unlink()
                except OSError:
                    pass
            if server is not None:
                server.server_close()


def cmd_hub_launch(a: argparse.Namespace) -> None:
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ready = Path(cfg["ready_path"])
    ready.unlink(missing_ok=True)
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "hub-serve", "--root", a.root, "--config", a.config]
    try:
        proc = subprocess.Popen(cmd, creationflags=flags | 0x01000000, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        breakaway = True
    except OSError:
        proc = subprocess.Popen(cmd, creationflags=flags, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        breakaway = False
    t0 = time.time()
    while time.time() - t0 < 40:
        if ready.exists():
            try:
                info = json.loads(ready.read_text(encoding="utf-8"))
                emit({"port": info["port"], "pid": info["pid"], "rule": info["rule"], "breakaway": breakaway})
                return
            except Exception:  # noqa: BLE001
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.3)
    emit({"error": "hub server did not become ready", "rc": proc.poll()})
    sys.exit(2)


def cmd_hub_stop(a: argparse.Namespace) -> None:
    cfg_path = Path(a.config)
    posted = False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ready = json.loads(Path(cfg["ready_path"]).read_text(encoding="utf-8"))
        req = urllib.request.Request(f"http://{cfg['bind_ip']}:{ready['port']}/shutdown", data=b"", method="POST",
                                     headers={"X-ProtoMind-Token": cfg["token"]})
        urllib.request.urlopen(req, timeout=10).read()
        posted = True
    except Exception:  # noqa: BLE001
        pass
    time.sleep(3.0)
    if (not posted) or fw_count() > 0:
        fw_remove_stale()
    emit({"shutdown_posted": posted, "firewall_rules_left": fw_count()})


# ---------------------------------------------------------------------------------------------
# Node-side: pull from hub (children)
# ---------------------------------------------------------------------------------------------
def cmd_pull(a: argparse.Namespace) -> None:
    root = Path(a.root)
    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg["url"].rstrip("/")
    hdr = {"X-ProtoMind-Token": cfg["token"]}
    try:
        req = urllib.request.Request(base + "/manifest", headers=hdr)
        manifest = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("ascii"))
        if manifest["manifest_sha256"] != cfg["manifest_sha256"] or manifest_digest(manifest["files"]) != cfg["manifest_sha256"]:
            emit({"error": "manifest sha mismatch"})
            sys.exit(3)
        pulled = skipped = 0
        nbytes = 0
        t0 = time.time()
        for rel, meta in sorted(manifest["files"].items()):
            if is_sealed_relpath(rel):
                emit({"error": f"sealed path in manifest: {rel}"})
                sys.exit(4)
            dest = root / norm_rel(rel)
            if dest.is_file() and dest.stat().st_size == meta["size"] and sha256_file(dest) == meta["sha256"]:
                skipped += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + f".tmp.{uuid.uuid4().hex[:8]}")
            h = hashlib.sha256()
            try:
                r = urllib.request.urlopen(urllib.request.Request(
                    base + "/file?p=" + urllib.parse.quote(rel, safe=""), headers=hdr), timeout=120)
                with open(part, "wb") as f:
                    while True:
                        b = r.read(4 * 1024 * 1024)
                        if not b:
                            break
                        h.update(b)
                        f.write(b)
                if h.hexdigest() != meta["sha256"]:
                    raise RuntimeError(f"sha mismatch for {rel}")
                os.replace(part, dest)
            finally:
                part.unlink(missing_ok=True)
            pulled += 1
            nbytes += meta["size"]
        (root / TMP_REL / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        emit({"pulled": pulled, "skipped": skipped, "bytes": nbytes, "elapsed_s": round(time.time() - t0, 1)})
    finally:
        try:
            cfg_path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------
# Home-side orchestration
# ---------------------------------------------------------------------------------------------
SMALL_FILE_LIMIT = 50 * 1024 * 1024


def stage_a_upload(manifest: dict[str, Any], manifest_path: Path, log: Any) -> dict[str, Any]:
    push_boot_and_manifest(HUB_HOST, manifest_path)
    aud = remote_call(HUB_HOST, "audit")
    need = list(aud["missing"]) + list(aud["mismatched"])
    log(f"[A] hub audit: matched {aud['matched']}/{aud['total']}, need upload {len(need)} files")
    if not need:
        return {"uploaded": 0}
    for rel in need:
        validate_sync_path(ROOT, rel)
    scratch = ROOT / "runs" / "cluster" / "_upload_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    zpath = scratch / "small.zip"
    big: list[tuple[str, str]] = []
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, rel in enumerate(need):
            p = ROOT / rel
            if manifest["files"][rel]["size"] <= SMALL_FILE_LIMIT:
                zf.write(p, rel)
                mapping[rel] = "zip"
            else:
                name = f"big{i}.bin"
                mapping[rel] = name
                big.append((rel, name))
    need_json = scratch / "need.json"
    need_json.write_text(json.dumps(mapping), encoding="utf-8")
    scp_put(HUB_HOST, zpath, f"{TMP_REL}/up/small.zip")
    for rel, name in big:
        log(f"[A] uploading large file {rel} ({manifest['files'][rel]['size'] / 2**20:.0f} MiB)")
        tmp_local = ROOT / rel
        dest = f"{HUB_HOST}:{REMOTE_ROOT_FWD}/{TMP_REL}/up/{name}"
        p = subprocess.run(["scp", "-q", *SSH_OPTS, tmp_local.name, dest], cwd=str(tmp_local.parent),
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=7200)
        if p.returncode != 0:
            raise RuntimeError(f"scp big file failed: {_decode(p.stderr)[:300]}")
    scp_put(HUB_HOST, need_json, f"{TMP_REL}/up/need.json")
    res = remote_call(HUB_HOST, "ingest", timeout=1800)
    if res.get("errors"):
        raise RuntimeError(f"hub ingest errors: {res['errors'][:5]}")
    aud2 = remote_call(HUB_HOST, "audit")
    if aud2["matched"] != aud2["total"]:
        raise RuntimeError(f"hub not fully matched after ingest: {aud2['missing'][:3]} {aud2['mismatched'][:3]}")
    for p in scratch.glob("*"):
        p.unlink(missing_ok=True)
    return {"uploaded": len(need), "ingested": res["ingested"]}


def stage_b_distribute(manifest: dict[str, Any], manifest_path: Path, log: Any, children: list[str]) -> dict[str, Any]:
    token = secrets.token_hex(32)
    uid = uuid.uuid4().hex[:8]
    hub_cfg_rel = f"{TMP_REL}/hub_cfg_{uid}.json"
    ready_rel = f"{TMP_REL}\\hub_ready_{uid}.json"
    cfg = {
        "root": REMOTE_ROOT, "manifest_path": f"{REMOTE_ROOT}\\{TMP_REL}\\manifest.json", "bind_ip": HUB_LAN_IP,
        "token": token, "ttl_seconds": 900, "idle_seconds": 180, "allowed_client_ips": firewall_remote_addresses(),
        "ready_path": f"{REMOTE_ROOT}\\{ready_rel}",
    }
    scratch = ROOT / "runs" / "cluster" / "_upload_tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    cfg_local = scratch / f"hub_cfg_{uid}.json"
    cfg_local.write_text(json.dumps(cfg), encoding="utf-8")
    scp_put(HUB_HOST, cfg_local, hub_cfg_rel)
    cfg_local.unlink()
    hub_cfg_remote = f"{REMOTE_ROOT}\\{TMP_REL}\\hub_cfg_{uid}.json"
    results: dict[str, Any] = {}
    try:
        launch = remote_call(HUB_HOST, "hub-launch", "--config", hub_cfg_remote, timeout=120)
        if "port" not in launch:
            raise RuntimeError(f"hub launch failed: {launch}")
        log(f"[B] hub server up on {HUB_LAN_IP}:{launch['port']} rule={launch['rule']} breakaway={launch['breakaway']}")

        def pull_one(host: str) -> dict[str, Any]:
            push_boot_and_manifest(host, manifest_path)
            pcfg = {"url": f"http://{HUB_LAN_IP}:{launch['port']}", "token": token,
                    "manifest_sha256": manifest["manifest_sha256"]}
            pl = scratch / f"pull_{host}_{uid}.json"
            pl.write_text(json.dumps(pcfg), encoding="utf-8")
            rel = f"{TMP_REL}/pull_{uid}.json"
            try:
                scp_put(host, pl, rel)
            finally:
                pl.unlink(missing_ok=True)
            return remote_call(host, "pull", "--config", f"{REMOTE_ROOT}\\{TMP_REL}\\pull_{uid}.json", timeout=900)

        with cf.ThreadPoolExecutor(max_workers=len(children)) as ex:
            futs = {ex.submit(pull_one, h): h for h in children}
            for f in cf.as_completed(futs):
                h = futs[f]
                try:
                    results[h] = f.result()
                    log(f"[B] {h}: {results[h]}")
                except Exception as e:  # noqa: BLE001
                    results[h] = {"error": repr(e)[:400]}
                    log(f"[B] {h}: ERROR {e!r}")
    finally:
        try:
            stop = remote_call(HUB_HOST, "hub-stop", "--config", hub_cfg_remote, timeout=120)
            log(f"[B] hub stop: {stop}")
            results["_hub_stop"] = stop
        except Exception as e:  # noqa: BLE001
            results["_hub_stop"] = {"error": repr(e)[:300]}
            log(f"[B] hub stop ERROR {e!r}")
    return results


def stage_c_verify(manifest: dict[str, Any], nodes: list[str], log: Any) -> dict[str, Any]:
    def one(h: str) -> dict[str, Any]:
        return remote_call(h, "audit", "--sealed-scan", "--fingerprint", timeout=300)

    per: dict[str, Any] = {}
    with cf.ThreadPoolExecutor(max_workers=len(nodes)) as ex:
        futs = {ex.submit(one, h): h for h in nodes}
        for f in cf.as_completed(futs):
            h = futs[f]
            try:
                per[h] = f.result()
            except Exception as e:  # noqa: BLE001
                per[h] = {"error": repr(e)[:400]}
    problems: list[str] = []
    fps: dict[str, dict[str, Any]] = {}
    for h in nodes:
        r = per[h]
        if "error" in r:
            problems.append(f"{h}: {r['error']}")
            continue
        if r["matched"] != r["total"]:
            problems.append(f"{h}: SHA mismatch matched={r['matched']}/{r['total']} missing={r['missing'][:3]} mismatched={r['mismatched'][:3]}")
        if r.get("sealed_found"):
            problems.append(f"{h}: SEALED FILES PRESENT {r['sealed_found']}")
        fps[h] = r["fingerprint"]
        if not r["fingerprint"].get("cuda_available"):
            problems.append(f"{h}: CUDA unavailable")
    ok_fp, diffs = fingerprints_consistent(fps) if fps else (False, {"all": ["no fingerprints"]})
    if not ok_fp:
        problems.append(f"fingerprint mismatch: {diffs}")
    report = {
        "nodes": nodes, "manifest_sha256": manifest["manifest_sha256"], "git_commit": manifest.get("git_commit"),
        "all_sha_match": all(r.get("matched") == r.get("total") for r in per.values() if "error" not in r) and not any("error" in r for r in per.values()),
        "sealed_files_total": sum(len(r.get("sealed_found", [])) for r in per.values() if "error" not in r),
        "fingerprint_consistent": ok_fp, "fingerprint_diffs": diffs, "problems": problems, "per_node": per,
    }
    log(f"[C] sha_all_match={report['all_sha_match']} sealed_total={report['sealed_files_total']} fp_consistent={ok_fp} problems={len(problems)}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync", help="home: full Stage A+B+C")
    s.add_argument("--extra-paths", nargs="*", default=[])
    s.add_argument("--nodes", nargs="*", default=ALL_NODES)
    s.add_argument("--skip-distribute", action="store_true")
    s.add_argument("--report", default="runs/cluster/sync_verify_latest.json")
    v = sub.add_parser("verify", help="home: Stage C only (uses the last manifest)")
    v.add_argument("--nodes", nargs="*", default=ALL_NODES)
    v.add_argument("--report", default="runs/cluster/sync_verify_latest.json")
    sub.add_parser("manifest", help="home: build and print manifest summary").add_argument("--extra-paths", nargs="*", default=[])
    for name in ("audit", "ingest", "hub-launch", "hub-serve", "hub-stop", "pull"):
        n = sub.add_parser(name)
        n.add_argument("--root", default=REMOTE_ROOT)
        n.add_argument("--config", default="")
        n.add_argument("--manifest", default="")
        n.add_argument("--sealed-scan", action="store_true")
        n.add_argument("--fingerprint", action="store_true")
    a = ap.parse_args()

    node_cmds = {"audit": cmd_audit, "ingest": cmd_ingest, "hub-launch": cmd_hub_launch, "hub-serve": cmd_hub_serve,
                 "hub-stop": cmd_hub_stop, "pull": cmd_pull}
    if a.cmd in node_cmds:
        node_cmds[a.cmd](a)
        return

    def log(msg: str) -> None:
        print(msg, flush=True)

    cache = ROOT / "runs" / "cluster" / "hash_cache.json"
    mpath = ROOT / "runs" / "cluster" / "manifest_latest.json"
    if a.cmd == "manifest":
        m = build_sync_manifest(ROOT, a.extra_paths, cache)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(m, ensure_ascii=True), encoding="utf-8")
        log(f"manifest: {m['n_files']} files, {m['total_bytes'] / 2**20:.0f} MiB, sha={m['manifest_sha256'][:16]} git={m['git_commit']}")
        return
    nodes = validate_hosts(a.nodes)
    t0 = time.time()
    if a.cmd == "sync":
        m = build_sync_manifest(ROOT, a.extra_paths, cache)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(m, ensure_ascii=True), encoding="utf-8")
        log(f"manifest: {m['n_files']} files, {m['total_bytes'] / 2**20:.0f} MiB, sha={m['manifest_sha256'][:16]} git={m['git_commit']}")
        if HUB_HOST not in nodes:
            raise SystemExit("hub work-pc-2 must be among --nodes")
        stage_a_upload(m, mpath, log)
        children = [h for h in nodes if h != HUB_HOST]
        if children and not a.skip_distribute:
            res_b = stage_b_distribute(m, mpath, log, children)
            bad = [h for h, r in res_b.items() if not h.startswith("_") and "error" in r]
            if bad:
                log(f"[B] FAILED nodes: {bad}")
            if res_b.get("_hub_stop", {}).get("firewall_rules_left", 0) not in (0,):
                log(f"[B] WARNING firewall rules left: {res_b.get('_hub_stop')}")
    else:
        m = json.loads(mpath.read_text(encoding="utf-8"))
    rep = stage_c_verify(m, nodes, log)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    rp = ROOT / a.report
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, ensure_ascii=True, indent=1), encoding="utf-8")
    log(f"report -> {rp} ({rep['elapsed_s']}s)")
    for pr in rep["problems"]:
        log("PROBLEM: " + pr)
    sys.exit(0 if not rep["problems"] else 1)


if __name__ == "__main__":
    main()
