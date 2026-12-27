$src = "Z:\Users\Kasirer\Phd\mouse_ear_project\tissue_model\results"
$dst = "D:\kasirer\model_results\phase1_hybrid_postfix"
$log = "D:\kasirer\model_results\phase1_hybrid_postfix\rebuild_scripts\copy_phase1.log"
New-Item -ItemType Directory -Force $dst | Out-Null
"START $(Get-Date -Format s)" | Out-File $log -Encoding utf8
# top-level tables/json (not the 35 GB of tarballs)
robocopy $src $dst /LEV:1 /XF *.tar.gz /R:2 /W:5 /NP /NFL /NDL /MT:8 | Out-Null
"TOPLEVEL rc=$LASTEXITCODE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
$pat = '^(fullmodel_v2(r[23])?_random_periodic_array\d_for_(E17|P0)|fullmodel_v2(r[23])?_ps0\.08556_ks0\.000_random_periodic_array\d_for_(E17|P0)|strictss_ps0\.(000|08556)_array\d_for_P0|ablstrict_ps0\.(000|08556)_array\d_for_P0ablated_\d+|random_periodic_array\d_for_(E17|P0))$'
$dirs = Get-ChildItem $src -Directory | Where-Object { $_.Name -match $pat }
"FOLDERS $($dirs.Count)" | Out-File $log -Append -Encoding utf8
$i = 0
foreach ($d in $dirs) {
    $i++
    robocopy $d.FullName (Join-Path $dst $d.Name) /E /R:2 /W:5 /NP /NFL /NDL /MT:8 | Out-Null
    "$i/$($dirs.Count) rc=$LASTEXITCODE $($d.Name) $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
}
"DONE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
