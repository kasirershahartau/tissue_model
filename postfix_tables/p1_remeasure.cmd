@echo off
cd /d C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8
set TISSUE_RESULTS_DIR=D:\kasirer\model_results\phase1_hybrid_postfix
set MPLBACKEND=Agg
set PYTHONPATH=C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8;C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model\tyssue\src
C:\Users\DavidS21\anaconda3\envs\tyssue\python.exe D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\p1_remeasure_local.py > D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\p1_remeasure.log 2>&1
echo EXIT %ERRORLEVEL% >> D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\p1_remeasure.log
