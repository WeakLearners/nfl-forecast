"""Every live module and every non-archive script must resolve its package imports.

A missing or renamed package fails here, not at 07:00 on a game day.
Scripts are parsed, not run, so no script has a side effect.
"""
import ast
import importlib
import pathlib
import pkgutil
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PKG = "nflforecast"
# old module use; stored names such as "nflprops.db" and "nflprops.inspector.on" are allowed
OLD = re.compile(r'(from|import) +nflprops|-m +nflprops|["\']nflprops\.(?!db["\']|inspector\.on)')


class ImportsResolve(unittest.TestCase):
    def test_package_is_the_worktree_copy(self):
        mod = importlib.import_module(PKG)
        self.assertEqual(pathlib.Path(mod.__file__).resolve().parent, ROOT / PKG)

    def test_every_package_module_imports(self):
        pkg = importlib.import_module(PKG)
        names = [m.name for m in pkgutil.walk_packages(pkg.__path__, PKG + ".")]
        self.assertTrue(names)
        for name in names:
            with self.subTest(module=name):
                importlib.import_module(name)

    def test_every_script_resolves_package_imports(self):
        scripts = [p for p in (ROOT / "scripts").rglob("*.py") if "archive" not in p.parts]
        self.assertTrue(scripts)
        for path in scripts:
            tree = ast.parse(path.read_text(), filename=str(path))  # also proves it compiles
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == PKG:
                    with self.subTest(script=str(path.relative_to(ROOT)), line=node.lineno):
                        mod = importlib.import_module(node.module)
                        for alias in node.names:
                            if alias.name != "*" and not hasattr(mod, alias.name):
                                importlib.import_module(f"{node.module}.{alias.name}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] == PKG:
                            with self.subTest(script=str(path.relative_to(ROOT)), line=node.lineno):
                                importlib.import_module(alias.name)

    def test_no_old_package_name_in_code(self):
        bad = []
        for path in list((ROOT / PKG).rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "tests").rglob("*.py")):
            if "archive" in path.parts or path.name == "test_imports.py":
                continue
            for i, line in enumerate(path.read_text().splitlines(), 1):
                if OLD.search(line):
                    bad.append(f"{path.relative_to(ROOT)}:{i}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
