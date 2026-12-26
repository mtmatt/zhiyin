"""What differs between macOS, Linux and Windows for the ranking daemon and
its tools: where its files live, file locks, the machine's hardware id, how
clients reach the daemon, and how the daemon is started again.

On macOS and Linux the daemon listens on a Unix socket in a folder only this
user can open. Windows' Python has no Unix sockets, so there it listens on
127.0.0.1 at a port it picks, written with a random token to `endpoint_file()`
(in the user's private local app data); a client's first line must be
{"op": "auth", "token": ...}.
"""

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys

MAC = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"


def support_dir(name="Zhiyin", linux_name="zhiyin"):
    """This user's folder for the daemon's socket, lock, log and settings."""
    if MAC:
        return os.path.expanduser(f"~/Library/Application Support/{name}")
    if WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local")
        return os.path.join(base, name)
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, linux_name)


SUPPORT = support_dir("Zhiyin", "zhiyin")
OLD_SUPPORT = support_dir("BestJuein", "best-juein")
SOCKET = os.path.join(SUPPORT, "engine.sock")  # macOS, Linux


def endpoint_file(path=SOCKET):
    """Windows: the file naming the port and token of the daemon whose
    socket would be `path` (beside it, so a test daemon has its own)."""
    return os.path.join(os.path.dirname(path), "engine.port")


# ---------------------------------------------------------------- locks

def try_lock(f):
    """Take an exclusive lock on the open file `f` without waiting; False if
    another process holds it. Held until the file is closed."""
    if WINDOWS:
        import msvcrt
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def unlock(f):
    """Release a lock try_lock took and close the file (Windows may release
    a lock only lazily on close: a daemon started right after would find it
    still held)."""
    if WINDOWS:
        import msvcrt
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    f.close()


# ---------------------------------------------------------------- machine

def hardware_uuid():
    """An id of this computer's hardware or installation, "" if unknown."""
    try:
        if MAC:
            import re
            out = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True, text=True
            ).stdout
            m = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
            return m.group(1) if m else ""
        if WINDOWS:
            import winreg
            # The 64-bit view: 32-bit Python would otherwise not find it.
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                                access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                return str(winreg.QueryValueEx(key, "MachineGuid")[0])
        for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    return f.read().strip()
    except OSError:
        pass
    return ""


# ---------------------------------------------------------------- endpoint

def listen(handler_class, path=SOCKET):
    """The daemon's server, listening where clients look for it; on Windows
    also writes endpoint_file(path). Its `token` is the token clients must send
    first (None for a Unix socket: the folder's mode keeps others out)."""
    import socketserver

    if WINDOWS:
        class Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
            daemon_threads = True
            allow_reuse_address = False

        server = Server(("127.0.0.1", 0), handler_class)
        server.token = secrets.token_hex(16)
        tmp = endpoint_file(path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"port": server.server_address[1], "token": server.token}, f)
        os.replace(tmp, endpoint_file(path))
        return server

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    server = Server(path, handler_class)
    server.token = None
    return server


def endpoint_in_use(path=SOCKET):
    """Whether a daemon already answers at the socket (a stale one is not
    one). On Windows never: the lock alone keeps a second daemon out, and a
    stale endpoint file's port may since belong to another program."""
    if WINDOWS:
        return False
    try:
        conn = connect(timeout=1, path=path)
    except OSError:
        return False
    conn.close()
    return True


def clear_endpoint(path=SOCKET):
    """Remove the socket or endpoint file a stopped daemon left."""
    path = endpoint_file(path) if WINDOWS else path
    if os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:  # Windows: a client may briefly have engine.port open
            pass


def connect(timeout=None, path=SOCKET):
    """A connected socket to the daemon. On Windows the token is sent, and
    the reply ({"ok": true}) is the first line to read. OSError if there is
    no daemon to reach."""
    if WINDOWS:
        try:
            with open(endpoint_file(path), encoding="utf-8") as f:
                endpoint = json.load(f)
            port, token = int(endpoint["port"]), str(endpoint["token"])
        except (ValueError, KeyError, TypeError) as exc:  # half-written or damaged
            raise ConnectionError(f"bad endpoint file: {exc!r}") from exc
        conn = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        conn.sendall((json.dumps({"op": "auth", "token": token}) + "\n").encode())
        return conn
    conn = socket.socket(socket.AF_UNIX)
    conn.settimeout(timeout)
    conn.connect(path)
    return conn


def request(req, timeout=5, path=SOCKET):
    """Send one request to the daemon and return its reply."""
    conn = connect(timeout, path)
    try:
        f = conn.makefile("rwb")
        if WINDOWS and not json.loads(f.readline() or "{}").get("ok"):
            raise ConnectionError("the daemon refused the endpoint file's token")
        f.write((json.dumps(req, ensure_ascii=False) + "\n").encode())
        f.flush()
        return json.loads(f.readline())
    finally:
        conn.close()


# ---------------------------------------------------------------- start

def start_daemon(repo, restart=False):
    """Start the ranking daemon through its login agent where one is
    installed (a no-op if it is running), else directly in the background.
    restart: a tool just stopped it, so start it again even if the agent
    still sees the old one exiting. On macOS without the agent, nothing: the
    input method starts the daemon itself when it needs one."""
    if MAC:
        uid = os.getuid()
        for label in ("org.zhiyin.engine.app", "org.zhiyin.engine"):
            job = f"gui/{uid}/{label}"
            if subprocess.run(["launchctl", "print", job], capture_output=True).returncode == 0:
                subprocess.run(["launchctl", "kickstart", *(["-k"] if restart else []), job], capture_output=True)
                return
        return
    if not WINDOWS and shutil.which("systemctl"):
        unit = "zhiyin-engine.service"
        if subprocess.run(["systemctl", "--user", "is-enabled", unit], capture_output=True).returncode == 0:
            subprocess.run(["systemctl", "--user", "restart" if restart else "start", unit], capture_output=True)
            return
    # Prefer the daemon executable of a bundled standalone Python beside `repo`
    # (python/bin/zhiyind or python\zhiyind.exe, the copy of the interpreter
    # the release builds add, e.g. under /opt/zhiyin or C:\Program Files\Zhiyin),
    # then the repository's virtual environment (the caller may be another
    # Python, as the IBus/PIME engine runs under its own), else ours.
    bundled = os.path.join(os.path.dirname(repo), "python", "zhiyind.exe") if WINDOWS \
        else os.path.join(os.path.dirname(repo), "python", "bin", "zhiyind")
    venv = os.path.join(repo, ".venv", "Scripts", "pythonw.exe") if WINDOWS \
        else os.path.join(repo, ".venv", "bin", "python")
    if os.path.exists(bundled):
        python = bundled
    elif os.path.exists(venv):
        python = venv
    else:
        python = sys.executable
    if WINDOWS and python.lower().endswith("python.exe"):
        python = python[: -len("python.exe")] + "pythonw.exe"  # no console window
    flags = 0x00000008 if WINDOWS else 0  # DETACHED_PROCESS
    os.makedirs(SUPPORT, mode=0o700, exist_ok=True)
    with open(os.path.join(SUPPORT, "server.log"), "ab") as log:
        subprocess.Popen(
            [python, os.path.join(repo, "ime", "server.py")],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=not WINDOWS, creationflags=flags,
        )
