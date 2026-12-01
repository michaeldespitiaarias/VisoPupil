# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec for VisoPupil: a self-contained build that needs no Python
# and no internet on the machine that runs it.
#
#   macOS:   VisoPupil.app            (build on the architecture to target:
#                                      Apple Silicon or Intel)
#   Windows: VisoPupil\VisoPupil.exe   (the whole VisoPupil folder is the app)
#
# Use packaging/build_macos.sh or packaging\build_windows.bat, which set up
# the pinned environment (packaging/requirements-lock.txt), run this spec,
# run the packaged app's own --selftest and zip the result.
#
# Both platforms build a folder ("onedir"), not a single self-extracting
# file: a single file has to unpack a few hundred MB to a temporary folder
# on every launch (slow from a USB stick, and a common antivirus trigger),
# and a macOS .app is a folder anyway.
#
# Module search paths below mirror the sys.path bootstrap at the top of
# app/VisoPupil GUI.py; a folder added there must be added here too. If the
# packaged app reports ModuleNotFoundError for a submodule of scipy,
# statsmodels or scikit-learn, add it to hiddenimports.

import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(SPEC)), ".."))
APP_NAME = "VisoPupil"
ENTRY = os.path.join(ROOT, "app", "VisoPupil GUI.py")

with open(ENTRY, encoding="utf-8") as fh:
    VERSION = re.search(r'^APP_VERSION = "([^"]+)"', fh.read(), re.M).group(1)

# Example projects offered by "Try an example project" on Home.
EXAMPLES = ['Demo Drug Combination', 'Demo Light Colours']

datas = [(os.path.join(ROOT, "assets"), "assets"),
         (os.path.join(ROOT, "LICENSE"), "."),
         (os.path.join(ROOT, "NOTICE"), ".")]
for example in EXAMPLES:
    datas.append((os.path.join(ROOT, "samples", "data", example),
                  os.path.join("samples", "data", example)))

a = Analysis(
    [ENTRY],
    pathex=[os.path.join(ROOT, p) for p in ['app', 'helpers', 'stats', 'viz', 'steps/timing', 'steps/preprocessing', 'steps/intake', 'steps/response', 'report']],
    binaries=[],
    datas=datas,
    # Matplotlib loads the PDF and PNG writers by name only when a figure
    # is saved, so the analysis cannot see them.
    hiddenimports=["selftest", "result_tables", "discrete_models", "locale_es", "matplotlib.backends.backend_pdf",
                   "matplotlib.backends.backend_agg", "contract",
                   "condition_families", "generate_report", "group_curves",
                   "group_key", "hypothesis_contrast", "metadata_io",
                   "mixed_anova", "mixed_effects", "repeated_mixed", "nway_anova",
                   "plot_functions", "plots_pupil",
                   "plr_metrics", "preprocessing", "pupil_pipeline",
                   "pupil_preprocessing", "recording_id", "rm_anova_nway",
                   "run", "stats_report", "stim_timing", "video_name"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter.test', 'pytest', 'IPython', 'jupyter', 'notebook', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'sphinx', 'docutils'],
    noarchive=False,
)
pyz = PYZ(a.pure)

version_info = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable,
        VarFileInfo, VarStruct, VSVersionInfo)
    nums = tuple(int(n) for n in (VERSION.split(".") + ["0"] * 4)[:4])
    version_info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums),
        kids=[
            StringFileInfo([StringTable("040904B0", [
                StringStruct("LegalCopyright", "Copyright (c) 2026 Michael D. Espitia Arias"),
                StringStruct("FileDescription", "VisoPupil - pupillary light reflex analysis"),
                StringStruct("FileVersion", VERSION),
                StringStruct("InternalName", APP_NAME),
                StringStruct("OriginalFilename", APP_NAME + ".exe"),
                StringStruct("ProductName", APP_NAME),
                StringStruct("ProductVersion", VERSION)])]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ])

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(ROOT, "assets",
                      "app_icon.ico" if sys.platform == "win32"
                      else "app_icon.icns"),
    version=version_info,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=APP_NAME + ".app",
        icon=os.path.join(ROOT, "assets", "app_icon.icns"),
        bundle_identifier="com.despitiaarias.visopupil",
        version=VERSION,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            # SciPy's Apple Silicon libraries need macOS 12.3;
            # build_macos.sh fails the build if any bundled library needs
            # more than what is declared here.
            "LSMinimumSystemVersion": (
                "12.3" if os.uname().machine == "arm64" else "11.0"),
            "LSApplicationCategoryType": "public.app-category.education",
            "NSHumanReadableCopyright": "Copyright (c) 2026 Michael D. Espitia Arias",
        },
    )
