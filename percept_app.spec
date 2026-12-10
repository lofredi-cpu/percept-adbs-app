# PyInstaller: eine einzelne PerceptApp.exe, alles enthalten (offline)
a = Analysis(['run_percept.py'], pathex=['.'], datas=[('percept_app/static', 'percept_app/static'), ('matlab', 'matlab')],
             hiddenimports=['scipy.signal', 'scipy.io', 'openpyxl', 'pybv', 'matplotlib.backends.backend_svg', 'matplotlib.backends.backend_pdf', 'matplotlib.backends.backend_agg'], excludes=['tkinter', 'PyQt5', 'PySide6', 'IPython'])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, name='PerceptApp', console=True, upx=False)
