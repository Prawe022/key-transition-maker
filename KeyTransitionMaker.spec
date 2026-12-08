# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

project = Path(SPEC).resolve().parent

datas = [
    (str(project / "models" / "skyseg_fp16.onnx"), "models"),
    (str(project / "assets" / "app.ico"), "assets"),
    (str(project / "assets" / "audio"), "assets/audio"),
    (str(project / "assets" / "key_shapes"), "assets/key_shapes"),
    (str(project / "THIRD_PARTY_NOTICES.txt"), "."),
    (str(project / "MODEL_LICENSE.txt"), "."),
]
datas += collect_data_files("imageio_ffmpeg", includes=["binaries/*"])

hiddenimports = [
    "onnxruntime.capi._pybind_state",
    "imageio_ffmpeg",
]

a = Analysis(
    ["main.py"],
    pathex=[str(project)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="钥匙转场制作",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(project / "assets" / "app.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="钥匙转场制作",
)
