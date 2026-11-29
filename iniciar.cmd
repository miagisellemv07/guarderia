@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "GUARDERIA_PY=.venv\Scripts\python.exe"
if exist "%GUARDERIA_PY%" goto instalar

echo Creando el entorno de Guarderia con Python 3.13...
py -3.13 -m venv .venv
if errorlevel 1 goto error_python

:instalar
echo Comprobando dependencias...
"%GUARDERIA_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto error_dependencias

echo Abriendo Guarderia...
"%GUARDERIA_PY%" demo.py
if errorlevel 1 goto error_demo

popd
exit /b 0

:error_python
echo Instala Python 3.13 de 64 bits con el iniciador py y vuelve a ejecutar iniciar.cmd.
goto error

:error_dependencias
echo No se pudieron instalar las dependencias. Revisa el error de pip y la conexion a Internet.
goto error

:error_demo
echo No se pudo abrir la demo. Revisa el mensaje de Python que aparece arriba.

:error
popd
pause
exit /b 1
