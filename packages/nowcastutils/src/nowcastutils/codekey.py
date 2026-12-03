"""Code keys: the repository's modules a job imports, and their digest.

A job's results depend on the code it runs, not on every file of the
packages it touches. `module_files` follows the imports of its entry
modules through the repository's own packages (`packages/*/src`), read
from their source without running them, so a change to a module the job
never imports leaves its key, and its results, as they are. `digest`
hashes the files found.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

PACKAGES = Path(__file__).resolve().parents[3]
"""The repository's `packages` folder, whose modules a key follows."""


def _origin(name: str) -> Path | None:
    """Return the file of module `name` if it is the repository's."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    path = Path(spec.origin).resolve()
    return path if path.is_relative_to(PACKAGES) else None


def _imported(path: Path, name: str) -> list[str]:
    """Return the modules a module's source may import, by name.

    Every `import a.b` and `from a import b` anywhere in it, functions
    included; `from a import b` names both `a` and `a.b`, as `b` may be
    either a module or a name in `a`.
    """
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    out: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                up = parts[: len(parts) - node.level + 1]
                base = ".".join([*up, base] if base else up)
            out.append(base)
            out += [f"{base}.{alias.name}" for alias in node.names]
    return out


def _with_parents(name: str) -> list[str]:
    """Return a module and its parent packages, which importing it runs."""
    parts = name.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def module_files(entries: Iterable[str]) -> list[str]:
    """Return the repository's files that modules `entries` import.

    Transitively, through the repository's own packages only; each
    module's parent packages are in too. Sorted paths.
    """
    seen: dict[str, Path] = {}
    todo = [p for e in entries for p in _with_parents(e)]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        path = _origin(name)
        if path is None:
            continue
        seen[name] = path
        for imported in _imported(path, name):
            todo += [p for p in _with_parents(imported) if p not in seen]
    return sorted({str(p) for p in seen.values()})


def digest(files: Sequence[str | Path], root: str | Path | None = None) -> str:
    """Return a 12-character digest of files' names and contents.

    Names relative to `root` when given (by default `PACKAGES`' parent),
    so checkouts at other paths give the same key.
    """
    base = Path(root) if root is not None else PACKAGES.parent
    h = hashlib.sha256()
    for f in sorted(Path(f).resolve() for f in files):
        name = f.relative_to(base) if f.is_relative_to(base) else Path(f.name)
        h.update(name.as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


# Keys over the functions, classes and constants a stage reaches.

MODULE_PART = "<module>"
"""The name of a module's part that runs on import: every top-level
statement that is neither a definition nor a plain constant."""

PURE_DECORATORS = frozenset(
    {
        "abstractmethod",
        "cache",
        "cached_property",
        "classmethod",
        "contextmanager",
        "dataclass",
        "final",
        "getter",
        "jit",
        "lru_cache",
        "njit",
        "overload",
        "property",
        "runtime_checkable",
        "setter",
        "staticmethod",
        "total_ordering",
        "wraps",
    }
)
"""Decorators that only wrap what they decorate. A definition with any
other decorator may be registered on import (a model registry), so it
runs with its module's import part."""

SKIPPED = frozenset({"nowcastutils.codekey", "nowcastutils.stages"})
"""Modules no key follows: they name caches and never shape an output."""

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@cache
def _search(root: Path) -> list[Path]:
    """Return where `root`'s modules are found.

    Its packages' sources, the workflow (`flowlib`) and the paper
    (`paperpipe`).
    """
    return [
        *sorted(root.glob("packages/*/src")),
        root / "workflow",
        root / "paper",
    ]


@cache
def _find(root: Path, name: str) -> Path | None:
    """Return the file of module `name` in `root`'s checkout, if any."""
    if name.endswith(".py"):
        path = root / name
        return path if path.is_file() else None
    rel = Path(*name.split("."))
    for base in _search(root):
        if (base / rel).with_suffix(".py").is_file():
            return (base / rel).with_suffix(".py")
        if (base / rel / "__init__.py").is_file():
            return base / rel / "__init__.py"
    return None


@cache
def _is_package(root: Path, name: str) -> bool:
    """Return whether `name` is a package (a folder) in `root`'s checkout."""
    rel = Path(*name.split("."))
    return any((base / rel).is_dir() for base in _search(root))


def _decorator_name(node: ast.expr) -> str:
    """Return a decorator's last name: `cache` of `functools.cache()`."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _strip(node: ast.AST) -> ast.AST:
    """Return a copy of `node` without docstrings, as only code counts."""
    node = copy.deepcopy(node)
    for sub in ast.walk(node):
        body = getattr(sub, "body", None)
        if (
            isinstance(sub, (*_DEFS, ast.Module))
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            sub.body = body[1:] or [ast.Pass()]
    return node


def _node_digest(nodes: Sequence[ast.AST]) -> str:
    """Return the digest of nodes' code, without layout or docstrings."""
    text = "\n".join(ast.dump(_strip(n)) for n in nodes)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _imports(nodes: Iterable[ast.AST]) -> list[ast.stmt]:
    """Return the import statements among nodes, outside definitions."""
    out: list[ast.stmt] = []
    todo = list(nodes)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(node)
        elif not isinstance(node, (*_DEFS, ast.Lambda)):
            todo += list(ast.iter_child_nodes(node))
    return out


def _absolute(node: ast.ImportFrom, package: str) -> str:
    """Return the module an import-from names, relative ones resolved."""
    base = node.module or ""
    if not node.level:
        return base
    parts = package.split(".")
    up = parts[: len(parts) - node.level + 1]
    return ".".join([*up, base] if base else up)


@dataclass
class _Module:
    """A module's source, read without running it."""

    name: str
    defs: dict[str, ast.AST] = field(default_factory=dict)
    prelude: list[ast.stmt] = field(default_factory=list)
    registered: dict[str, list[ast.expr]] = field(default_factory=dict)
    main: list[ast.stmt] = field(default_factory=list)
    imports: list[ast.stmt] = field(default_factory=list)


@cache
def _read(path: Path, stamp: tuple[int, int], name: str) -> _Module:  # noqa: ARG001
    """Return module `name` at `path` (`stamp` keys the cache)."""
    tree = ast.parse(path.read_text())
    mod = _Module(name)
    for node in tree.body:
        if isinstance(node, _DEFS):
            mod.defs[node.name] = node
            kept = [
                d
                for d in node.decorator_list
                if _decorator_name(d) not in PURE_DECORATORS
            ]
            if kept:
                mod.registered[node.name] = kept
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and all(
            isinstance(t, (ast.Name, ast.Tuple)) for t in _targets(node)
        ):
            for t in _targets(node):
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        mod.defs[n.id] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            pass
        elif isinstance(node, ast.Expr) and isinstance(
            node.value, ast.Constant
        ):
            pass  # a docstring
        elif _is_main(node):
            mod.main.append(node)
        else:
            mod.prelude.append(node)
    mod.imports = _imports(tree.body)
    return mod


def _is_main(node: ast.stmt) -> bool:
    """Return whether `node` is `if __name__ == "__main__":`."""
    test = getattr(node, "test", None)
    return (
        isinstance(node, ast.If)
        and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and any(
            isinstance(c, ast.Constant) and c.value == "__main__"
            for c in test.comparators
        )
    )


def _targets(node: ast.Assign | ast.AnnAssign) -> list[ast.expr]:
    return node.targets if isinstance(node, ast.Assign) else [node.target]


Target = tuple[str, str | None]
"""What a name refers to: (module, name) for a part, (module, None) for a
module."""


class _Closure:
    """The parts that roots reach in one checkout."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.parts: dict[str, str] = {}
        self.modules: dict[str, _Module | None] = {}
        self.whole: set[str] = set()
        self.readers: dict[str, set[str]] = {}
        # Definitions a decorator registers: (module, name), the decorator
        # and the registries (its module's constants) it writes to.
        self.pending: list[tuple[Target, str, set[str]]] = []
        # What each registration call names, by its first argument.
        self.registered: dict[str, list[Target]] = {}

    def module(self, name: str) -> _Module | None:
        if name in SKIPPED:
            return None
        if name not in self.modules:
            path = _find(self.root, name)
            if path is None:
                self.modules[name] = None
            else:
                st = path.stat()
                self.modules[name] = _read(
                    path, (st.st_mtime_ns, st.st_size), name
                )
        return self.modules[name]

    def exists(self, name: str) -> bool:
        if name in SKIPPED:
            return False
        return self.module(name) is not None or (
            not name.endswith(".py") and _is_package(self.root, name)
        )

    def package(self, name: str) -> str:
        if name.endswith(".py"):
            return ""
        path = _find(self.root, name)
        if path is not None and path.name == "__init__.py":
            return name
        return name.rpartition(".")[0]

    # Names.

    def bindings(
        self, imports: Iterable[ast.stmt], package: str
    ) -> tuple[dict[str, tuple[str, str | None]], list[str], list[str]]:
        """Return names that imports bind, modules they run, star modules."""
        bound: dict[str, tuple[str, str | None]] = {}
        run: list[str] = []
        star: list[str] = []
        for node in imports:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    run.append(alias.name)
                    if alias.asname:
                        bound[alias.asname] = (alias.name, None)
                    else:
                        top = alias.name.split(".")[0]
                        bound[top] = (top, None)
            elif isinstance(node, ast.ImportFrom):
                base = _absolute(node, package)
                run.append(base)
                for alias in node.names:
                    if alias.name == "*":
                        star.append(base)
                    else:
                        bound[alias.asname or alias.name] = (base, alias.name)
                        # Importing a submodule by name runs it.
                        run.append(f"{base}.{alias.name}")
        return bound, run, star

    def resolve_import(
        self, base: str, name: str | None, depth: int = 0
    ) -> Target | None:
        if name is None:
            return (base, None) if self.exists(base) else None
        sub = f"{base}.{name}"
        if self.exists(sub):
            return (sub, None)
        return self.attribute(base, name, depth + 1)

    def attribute(self, mod: str, name: str, depth: int = 0) -> Target | None:
        """Return what `mod.name` is; the whole module if it is not found."""
        found = self.lookup(mod, name, depth)
        if found is None and self.exists(mod):
            return (mod, None)
        return found

    def lookup(self, mod: str, name: str, depth: int = 0) -> Target | None:
        """Return what `name` is in module `mod`, None if not the repo's."""
        m = self.module(mod)
        if m is None or depth > 20:
            if self.exists(f"{mod}.{name}"):
                return (f"{mod}.{name}", None)
            return None
        if name in m.defs:
            return (mod, name)
        bound, _, star = self.bindings(m.imports, self.package(mod))
        if name in bound:
            return self.resolve_import(*bound[name], depth=depth)
        if self.exists(f"{mod}.{name}"):
            return (f"{mod}.{name}", None)
        for s in star:
            found = self.lookup(s, name, depth + 1)
            if found is not None:
                return found
        return None

    # Reaching.

    def reach_module(self, name: str) -> None:
        """Import `name`: its parents, its import part and its imports."""
        parts = name.split(".") if not name.endswith(".py") else [name]
        for i in range(len(parts)):
            mod = ".".join(parts[: i + 1])
            key = f"{mod}:{MODULE_PART}"
            if key in self.parts:
                continue
            m = self.module(mod)
            if m is None:
                continue
            self.parts[key] = _node_digest(m.prelude)
            _, run, _ = self.bindings(m.imports, self.package(mod))
            for r in run:
                if self.exists(r):
                    self.reach_module(r)
            for node in m.prelude:
                self.walk(mod, node, {}, key)
            for name_, decorators in m.registered.items():
                for d in decorators:
                    self.walk(mod, d, {}, "<decorator>")
                    func = d.func if isinstance(d, ast.Call) else d
                    self.register(mod, [(mod, name_)], func)

    def reach_part(self, mod: str, name: str) -> None:
        key = f"{mod}:{name}"
        if key in self.parts:
            return
        m = self.module(mod)
        if m is None or name not in m.defs:
            raise KeyError(key)
        node = m.defs[name]
        self.parts[key] = _node_digest([node])
        self.reach_module(mod)
        # A definition's own imports, inside its body.
        inner = [
            n
            for n in ast.walk(node)
            if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        local, run, _ = self.bindings(inner, self.package(mod))
        for r in run:
            if self.exists(r):
                self.reach_module(r)
        self.walk(mod, node, local, key)

    def registries(
        self,
        mod: str,
        func: ast.AST,
        local: dict[str, tuple[str, str | None]] | None = None,
        seen: frozenset[str] = frozenset(),
    ) -> set[str]:
        """Return the registries (module constants) a function writes to.

        Empty unless `func` names one of the repository's functions whose
        code names a constant of its own module, or that registers
        through another such function in a call whose result it drops.
        """
        target = self.expr_target(mod, func, local)
        if target is None or target[1] is None:
            return set()
        dm, dn = target[0], str(target[1])
        key = f"{dm}:{dn}"
        m = self.module(dm)
        if m is None or key in seen:
            return set()
        node = m.defs.get(dn)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return set()
        defs = m.defs
        out = {
            f"{dm}:{n.id}"
            for n in ast.walk(node)
            if isinstance(n, ast.Name)
            and n.id in defs
            and isinstance(defs[n.id], (ast.Assign, ast.AnnAssign))
        }
        for n in ast.walk(node):
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                out |= self.registries(dm, n.value.func, None, seen | {key})
        return out

    def register(
        self,
        mod: str,
        targets: list[Target],
        func: ast.AST,
        local: dict[str, tuple[str, str | None]] | None = None,
    ) -> None:
        """Note what a decorator or a registration call registers.

        Each target is reached once code other than the registering
        function reads a registry that function writes (`settle`); at
        once if the function is not the repository's own or writes no
        registry, as then nothing can be followed.
        """
        registries = self.registries(mod, func, local)
        if not registries:
            for t in targets:
                self.reach(t)
            return
        owner = self.expr_target(mod, func, local)
        name = f"{owner[0]}:{owner[1]}" if owner else ""
        for t in targets:
            self.pending.append((t, name, registries))

    def settle(self) -> None:
        """Reach what is registered where its registry is read."""
        done = False
        while not done:
            done = True
            for target, func, registries in self.pending:
                key = f"{target[0]}:{target[1]}"
                if key in self.parts or target[0] in self.whole:
                    continue
                if any(
                    self.readers.get(r, set()) - {func, "<decorator>"}
                    for r in registries
                ):
                    self.reach(target)
                    done = False

    def expr_target(
        self,
        mod: str,
        node: ast.AST,
        local: dict[str, tuple[str, str | None]] | None = None,
    ) -> Target | None:
        """Return what a name or attribute chain in module `mod` names."""
        chain: list[str] = []
        while isinstance(node, ast.Attribute):
            chain.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        if local and node.id in local:
            target = self.resolve_import(*local[node.id])
        else:
            target = self.lookup(mod, node.id)
        chain.reverse()
        while target is not None and target[1] is None and chain:
            target = self.attribute(target[0], chain.pop(0))
        return target

    def reach_whole(self, mod: str) -> None:
        if mod in self.whole:
            return
        self.whole.add(mod)
        self.reach_module(mod)
        m = self.module(mod)
        for name in m.defs if m else ():
            self.reach_part(mod, name)
        if m is not None and m.main:
            key = f"{mod}:__main__"
            self.parts[key] = _node_digest(m.main)
            for node in m.main:
                self.walk(mod, node, {}, key)

    def reach(self, target: Target) -> None:
        mod, name = target
        if name is None:
            self.reach_whole(mod)
        else:
            m = self.module(mod)
            if m is not None and name in m.defs:
                self.reach_part(mod, name)
            else:
                self.reach_whole(mod)

    def walk(
        self,
        mod: str,
        node: ast.AST,
        local: dict[str, tuple[str, str | None]],
        owner: str,
    ) -> None:
        """Reach every repository name that `node`'s code refers to.

        `owner` is the part whose code it is, noted as a reader of each.
        """
        registrations: list[ast.Call] = []
        for target in self.refs(mod, node, local, registrations):
            if target[1] is not None:
                self.readers.setdefault(f"{target[0]}:{target[1]}", set()).add(
                    owner
                )
            self.reach(target)
        for call in registrations:
            self.walk(mod, call.func, local, owner)
            args = [*call.args, *(k.value for k in call.keywords)]
            targets = [t for a in args for t in self.refs(mod, a, local)]
            first = call.args[0] if call.args else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                self.registered[first.value] = targets
            self.register(mod, targets, call.func, local)

    def refs(
        self,
        mod: str,
        node: ast.AST,
        local: dict[str, tuple[str, str | None]],
        registrations: list[ast.Call] | None = None,
    ) -> list[Target]:
        """Return the repository names `node`'s code refers to.

        A call whose result is dropped, to a function that writes a
        registry, goes to `registrations` instead, when given.
        """
        out: list[Target] = []

        def reach(target: Target) -> None:
            out.append(target)

        def find(name: str) -> Target | None:
            if name in local:
                return self.resolve_import(*local[name])
            return self.lookup(mod, name)

        def visit(n: ast.AST) -> None:
            if (
                registrations is not None
                and isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Call)
                and self.registries(mod, n.value.func, local)
            ):
                registrations.append(n.value)
                return
            if isinstance(n, ast.Attribute):
                chain: list[str] = []
                cur: ast.AST = n
                while isinstance(cur, ast.Attribute):
                    chain.append(cur.attr)
                    cur = cur.value
                if not isinstance(cur, ast.Name):
                    visit(cur)
                    return
                target = find(cur.id)
                chain.reverse()
                while target is not None and target[1] is None and chain:
                    target = self.attribute(target[0], chain.pop(0))
                if target is not None:
                    reach(target)
                return
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                target = find(n.id)
                if target is not None:
                    reach(target)
                return
            for c in ast.iter_child_nodes(n):
                visit(c)

        visit(node)
        return out


def closure(
    roots: Iterable[str],
    root: str | Path | None = None,
    *,
    registries: bool = True,
) -> _Closure:
    """Return the closure of roots in `root`'s checkout (`parts`)."""
    base = Path(root).resolve() if root is not None else PACKAGES.parent
    found = _Closure(base)
    for r in roots:
        mod, _, name = r.partition(":")
        if found.module(mod) is None:
            raise KeyError(r)
        if name:
            found.reach_part(mod, name)
        else:
            found.reach_whole(mod)
    if registries:
        found.settle()
    return found


def parts(
    roots: Iterable[str],
    root: str | Path | None = None,
    *,
    registries: bool = True,
) -> dict[str, str]:
    """Return the parts roots reach, each named `module:name`, by digest.

    A root is a module (`a.b`, every part of it), or one of its
    functions, classes or constants (`a.b:f`); a module may be a file of
    the checkout (`workflow/scripts/x.py:f`). From each, the parts its
    code names are followed through the repository's modules, read from
    source in `root` (by default this checkout) without running them: a
    function, class or constant by its code, and each module reached by
    what runs on its import (`MODULE_PART`). A module used as a value, or
    a name not found in it, takes the whole module, so a key misses no
    part a stage could run. Docstrings, comments and layout are not code.

    What a registry holds (a model registered on import) is reached
    where code reads the registry, unless `registries` is false: then
    only what the roots name, as for one model of many.
    """
    found = closure(roots, root, registries=registries)
    return dict(sorted(found.parts.items()))


def parts_digest(found: Mapping[str, str]) -> str:
    """Return a 12-character digest of parts and their digests."""
    text = "".join(f"{k}={v}\n" for k, v in sorted(found.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def equivalent(
    found: Mapping[str, str], record: Sequence[Mapping[str, Any]]
) -> dict[str, str]:
    """Return parts with each proven change mapped back to its old code.

    An entry of `record` gives, for each part a change touched, its old
    and new digests ("" where the part did not exist), and the test that
    proves the change leaves outputs bit for bit as they were. When every
    part of an entry is at its new digest, those parts take their old
    digests, so the key, and the cache, are the old ones.
    """
    out = dict(found)
    changed = True
    while changed:
        changed = False
        for entry in record:
            pairs = entry["parts"]
            if all(
                out.get(k, "") == new for k, (_, new) in pairs.items()
            ) and any(old != new for old, new in pairs.values()):
                for k, (old, _) in pairs.items():
                    if old:
                        out[k] = old
                    else:
                        out.pop(k, None)
                changed = True
    return out
