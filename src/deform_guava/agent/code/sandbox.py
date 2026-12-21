"""Run model-written Python in a child process with a persistent namespace.

The code harness hands code strings to ``Sandbox.run``. The code runs in a child Python process whose namespace
survives across calls, like a notebook kernel. The parent injects *handlers*: named callables that execute in the
parent (they drive the simulated robot) and appear in the child as plain functions (``"done"`` -> ``done(...)``) or
as methods of proxy objects (``"arm.move_to"`` -> ``arm.move_to(...)``). A handler call pickles its arguments to the
parent, runs the handler in the thread that called ``run()``, and pickles the return value back; if the handler
raises, the child raises ``HandlerError`` at the model's call site.

The child (``python -m deform_guava.agent.code.sandbox <fd>``, numpy and scipy only, never the simulator) starts on
the first ``run()``. On a timeout or a crash it is killed and a fresh one starts on the next ``run()``, so the
namespace is lost. The time limit counts the child's own work, not the time handlers take, so a long motion in
simulated time never times a call out. ``run(idle=...)`` is entered while the parent waits on the child, so a batched
scene keeps stepping the other episodes meanwhile. Isolation is for crashes, hangs and timeouts only, not security:
the child runs with the parent's permissions.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import io
import linecache
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any, Callable

_FILENAME = "<agent>"
_MODULE = "deform_guava.agent.code.sandbox"


@dataclass
class RunResult:
    """Outcome of one ``Sandbox.run``: captured output, traceback or None, and whether it timed out."""

    output: str
    error: str | None
    timed_out: bool


class HandlerError(Exception):
    """Raised in the child when a parent handler failed; the message is "<ExcType>: <message>"."""


HandlerError.__module__ = "builtins"


class _ChildDied(Exception):
    pass


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    return f"{text[:head]}\n... [{len(text) - limit} chars truncated] ...\n{text[len(text) - (limit - head):]}"


class _Proxy:
    def __init__(self, name: str, methods: dict[str, Callable]):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_methods", methods)
        self.__dict__.update(methods)

    def __repr__(self) -> str:
        return f"<{self._name}: {', '.join(sorted(self._methods))}>"

    def __dir__(self) -> list[str]:
        return sorted(self._methods)


def _make_call(conn, name: str, doc: str) -> Callable:
    def call(*args, **kwargs):
        conn.send(("call", name, args, kwargs))
        kind, payload = conn.recv()
        if kind == "raise":
            raise HandlerError(payload) from None
        return payload

    call.__name__ = name.rsplit(".", 1)[-1]
    call.__qualname__ = name
    call.__doc__ = doc
    return call


def _format_error(exc: BaseException) -> str:
    te = traceback.TracebackException(type(exc), exc, exc.__traceback__)
    te.stack = traceback.StackSummary.from_list([f for f in te.stack if f.filename not in (__file__, ast.__file__)])
    return "".join(te.format())


def _execute(code: str, ns: dict, max_chars: int) -> tuple[str, str | None]:
    """Exec ``code`` in ``ns``, echoing a trailing expression's repr like a notebook cell."""
    buf = io.StringIO()
    saved = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buf
    error = None
    try:
        linecache.cache[_FILENAME] = (len(code), None, code.splitlines(True), _FILENAME)
        tree = ast.parse(code, _FILENAME, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, _FILENAME, "exec"), ns)
        if last is not None:
            value = eval(compile(last, _FILENAME, "eval"), ns)
            if value is not None:
                buf.write(repr(value) + "\n")
    except BaseException as e:
        error = _format_error(e)
    finally:
        sys.stdout, sys.stderr = saved
    return truncate(buf.getvalue(), max_chars), error


def _child_main(fd: int) -> None:
    """Child entry point: build the namespace, run the preamble, then serve exec requests."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    conn = Connection(fd)
    _, specs, preamble, max_chars = conn.recv()
    ns: dict[str, Any] = {"__name__": "__agent__", "__builtins__": builtins, "HandlerError": HandlerError}
    objects: dict[str, dict[str, Callable]] = {}
    for name, doc in specs.items():
        if "." in name:
            obj, method = name.split(".", 1)
            objects.setdefault(obj, {})[method] = _make_call(conn, name, doc)
        else:
            ns[name] = _make_call(conn, name, doc)
    for obj, methods in objects.items():
        ns[obj] = _Proxy(obj, methods)
    out, err = _execute(preamble, ns, max_chars) if preamble else ("", None)
    conn.send(("ready", out, err))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg[0] != "exec":
            return
        conn.send(("result", *_execute(msg[1], ns, max_chars)))


def _stop_child(proc: subprocess.Popen, conn: Connection) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(2.0)
    finally:
        conn.close()


def _describe(name: str, fn: Callable) -> str:
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    return f"{name}{sig}\n\n{inspect.getdoc(fn) or ''}".rstrip()


class Sandbox:
    """A persistent Python namespace in a child process, with parent-side handlers.

    The child starts on the first ``run()`` and again after a timeout, a crash or ``reset()``. ``run()`` holds a
    lock, so calls are serialized.
    """

    def __init__(self, handlers: dict[str, Callable[..., Any]], preamble: str = "", timeout_s: float = 120.0,
                 max_output_chars: int = 20000):
        bare = {n for n in handlers if "." not in n}
        for name in handlers:
            parts = name.split(".")
            if len(parts) > 2 or not all(p.isidentifier() for p in parts):
                raise ValueError(f"handler name {name!r} must be 'name' or 'obj.method'")
            if len(parts) == 2 and parts[0] in bare:
                raise ValueError(f"handler {name!r} clashes with bare handler {parts[0]!r}")
        self.handlers = dict(handlers)
        self.preamble = preamble
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars
        self._specs = {n: _describe(n, fn) for n, fn in handlers.items()}
        self._lock = threading.Lock()
        self._proc = self._conn = self._finalizer = None

    def _start(self) -> None:
        parent, child = socket.socketpair()
        src = str(Path(__file__).resolve().parents[3])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
        try:
            self._proc = subprocess.Popen([sys.executable, "-m", _MODULE, str(child.fileno())],
                                          pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, env=env)
        finally:
            child.close()
        self._conn = Connection(parent.detach())
        self._finalizer = weakref.finalize(self, _stop_child, self._proc, self._conn)
        self._send(("init", self._specs, self.preamble, self.max_output_chars))
        if not self._conn.poll(max(60.0, self.timeout_s)):
            self._kill()
            raise RuntimeError("sandbox child did not start in time")
        try:
            _, out, err = self._conn.recv()
        except (EOFError, OSError):
            self._kill()
            raise RuntimeError("sandbox child died during startup") from None
        if err is not None:
            self._kill()
            raise RuntimeError(f"sandbox preamble failed:\n{out}{err}")

    def _kill(self) -> None:
        if self._finalizer is not None:
            self._finalizer()
        self._proc = self._conn = self._finalizer = None

    def _send(self, obj) -> None:
        try:
            self._conn.send_bytes(ForkingPickler.dumps(obj))
        except OSError:
            raise _ChildDied from None

    def _dispatch(self, name: str, args: tuple, kwargs: dict) -> None:
        try:
            value = self.handlers[name](*args, **kwargs)
        except Exception as e:
            self._send(("raise", f"{type(e).__name__}: {e}"))
            return
        try:
            payload = ForkingPickler.dumps(("ret", value))
        except Exception as e:
            self._send(("raise", f"handler {name!r} returned an unpicklable value: {type(e).__name__}: {e}"))
            return
        try:
            self._conn.send_bytes(payload)
        except OSError:
            raise _ChildDied from None

    def _receive(self, budget: float, idle) -> tuple[object, float]:
        """The child's next message, or None once ``budget`` seconds of waiting have passed; and the seconds
        waited."""
        t0 = time.monotonic()
        with idle():
            while True:
                left = budget - (time.monotonic() - t0)
                if left <= 0:
                    return None, time.monotonic() - t0
                if self._conn.poll(min(left, 0.2)):
                    break
        waited = time.monotonic() - t0
        try:
            return self._conn.recv(), waited
        except (EOFError, OSError):
            raise _ChildDied from None

    def run(self, code: str, timeout_s: float | None = None, idle: Callable = nullcontext) -> RunResult:
        """Run ``code`` in the persistent namespace. The limit counts only the time spent waiting on the child, not
        the time handlers take; ``idle()`` is entered for every such wait."""
        limit = self.timeout_s if timeout_s is None else timeout_s
        with self._lock:
            if self._proc is None:
                self._start()
            used = 0.0
            try:
                self._send(("exec", code))
                while True:
                    try:
                        msg, waited = self._receive(limit - used, idle)
                    except _ChildDied:
                        raise
                    except Exception as e:
                        self._send(("raise", f"could not pass arguments to the handler: {type(e).__name__}: {e}"))
                        continue
                    used += waited
                    if msg is None:
                        self._kill()
                        return RunResult("", f"TimeoutError: code exceeded the {limit:g} s limit; "
                                             "the process was killed and the namespace was reset.", True)
                    if msg[0] == "result":
                        return RunResult(msg[1], msg[2], False)
                    self._dispatch(*msg[1:])
            except _ChildDied:
                try:
                    code_ = self._proc.wait(1.0)
                except subprocess.TimeoutExpired:
                    code_ = None
                self._kill()
                return RunResult("", f"ChildProcessError: the process died (exit code {code_}); "
                                     "the namespace was reset.", False)
            except BaseException:
                self._kill()
                raise

    def reset(self) -> None:
        """Discard the namespace; the next ``run()`` starts a fresh child and re-runs the preamble."""
        with self._lock:
            self._kill()

    def close(self) -> None:
        """Stop the child. Idempotent; also runs on garbage collection and at interpreter exit."""
        self._kill()


if __name__ == "__main__":
    _child_main(int(sys.argv[1]))
