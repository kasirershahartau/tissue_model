@echo off
cd /d C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8
set TISSUE_RESULTS_DIR=D:\kasirer\model_results\phase1_hybrid_postfix
set MPLBACKEND=Agg
set PYTHONWARNINGS=ignore
set PYTHONPATH=C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8;C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model\tyssue\src
set PY=C:\Users\DavidS21\anaconda3\envs\tyssue\python.exe
set LOG=D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\p1_rerun_t0.log
echo START > %LOG%
echo ===STEP reverse events >> %LOG%
%PY% -u count_reverse_events.py --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP events at 0.08556 >> %LOG%
%PY% -u add_fullmodel_events.py --pt 0.08556 --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP edge stress >> %LOG%
%PY% -u build_edge_stress_table.py --pT 0 0.08556 --workers 6 >> %LOG% 2>&1 || goto fail
echo ALLDONE >> %LOG%
exit /b 0
:fail
echo FAILED >> %LOG%
