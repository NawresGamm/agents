@echo off
echo ============================================
echo   Installation du projet LangGraph
echo ============================================

echo.
echo [1/4] Creation de l'environnement virtuel...
python -m venv venv

echo.
echo [2/4] Activation de l'environnement...
call venv\Scripts\activate

echo.
echo [3/4] Installation des dependances...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo [4/4] Verification de l'installation...
python test_install.py

echo.
echo ============================================
echo   Installation terminee !
echo   Pour activer le venv : venv\Scripts\activate
echo   Pour lancer le pipeline : python pipeline.py
echo   Pour demarrer depuis l'agent 2 : python pipeline.py --start agent2
echo   Pour demarrer depuis l'agent 3 : python pipeline.py --start agent3
echo ============================================
pause
