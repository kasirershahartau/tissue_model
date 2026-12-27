@echo off
rem Rebuild the phase-1 hybrid tables after the edge-tension fix, with the code
rem at c4c23d8 (worktree) and the local copy of the archived runs.
cd /d C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8
set TISSUE_RESULTS_DIR=D:\kasirer\model_results\phase1_hybrid_postfix
set MPLBACKEND=Agg
set PYTHONPATH=C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model_tables_c4c23d8;C:\Users\Kasirer\Phd\mouse_ear_project\tissue_model\tyssue\src
set PY=C:\Users\DavidS21\anaconda3\envs\tyssue\python.exe
set LOG=D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\p1_run_all.log
echo START %DATE% %TIME% > %LOG%

echo ===STEP reverse events >> %LOG%
%PY% count_reverse_events.py --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP events at 0.08556 >> %LOG%
%PY% add_fullmodel_events.py --pt 0.08556 --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP face stress pT 0 >> %LOG%
%PY% face_stress_ps0_groups.py --psigma 0 --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP face stress pT 0.08556 >> %LOG%
%PY% face_stress_ps0_groups.py --psigma 0.08556 --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP face stress table >> %LOG%
%PY% plot_face_stress_groups.py >> %LOG% 2>&1 || goto fail
echo ===STEP edge stress >> %LOG%
%PY% build_edge_stress_table.py --pT 0 0.08556 --workers 6 >> %LOG% 2>&1 || goto fail
echo ===STEP experimental tables >> %LOG%
%PY% build_experimental_tables.py >> %LOG% 2>&1 || goto fail
echo ===STEP ablation table >> %LOG%
%PY% build_ablation_table.py >> %LOG% 2>&1 || goto fail
echo ===STEP ablation distance vs experiment >> %LOG%
%PY% compare_ablation_distance_to_experiment.py --stage P0 >> %LOG% 2>&1 || goto fail
echo ALLDONE %DATE% %TIME% >> %LOG%
exit /b 0
:fail
echo FAILED rc=%ERRORLEVEL% %DATE% %TIME% >> %LOG%
exit /b 1
