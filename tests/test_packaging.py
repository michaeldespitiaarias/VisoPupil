"""
The standalone build only contains the modules PyInstaller can see. A
module the GUI loads by name at first use (so that the window opens
before the engines load) is invisible to that analysis and has to be
listed in packaging/build.spec's hiddenimports. Identical in every
application; checks specific to one application are in
tests/test_packaging_app.py.
"""
import ast
import glob
import os
import re

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_GUI = glob.glob(os.path.join(_ROOT, "app", "* GUI.py"))[0]
_SPEC = os.path.join(_ROOT, "packaging", "build.spec")


def _loaded_by_name():
    with open(_GUI, encoding="utf-8") as fh:
        src = fh.read()
    names = set(re.findall(
        r'(?:_lazy|_LazyModule|import_module)\("([A-Za-z_]+)"', src))
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "_WARM_MODULES"):
            names |= set(ast.literal_eval(node.value))
    return names - {"numpy", "pandas"}


def _hidden_imports():
    with open(_SPEC, encoding="utf-8") as fh:
        block = re.search(r"hiddenimports=\[(.*?)\]", fh.read(), re.S)
    return set(re.findall(r'"([^"]+)"', block.group(1)))


def test_every_module_loaded_by_name_is_bundled():
    missing = sorted(_loaded_by_name() - _hidden_imports())
    assert not missing, f"add to hiddenimports in build.spec: {missing}"


def test_the_spanish_interface_is_bundled():
    assert "locale_es" in _hidden_imports()


def test_the_license_is_bundled_and_readable():
    with open(_SPEC, encoding="utf-8") as fh:
        spec = fh.read()
    for name in ("LICENSE", "NOTICE"):
        if os.path.exists(os.path.join(_ROOT, name)):
            assert f'os.path.join(ROOT, "{name}"), "."' in spec, name
    from runtime_support import license_text
    assert "PolyForm Noncommercial License 1.0.0" in license_text()
