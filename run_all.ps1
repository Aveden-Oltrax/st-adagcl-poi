# Runs every experiment in the paper, then builds the tables and figures.
# Usage (from project/adagcl-exp):  powershell -ExecutionPolicy Bypass -File run_all.ps1 [-Datasets nyc,gowalla]
# Finished runs are skipped, so the script can be re-run after an interruption.
# Budget on a GTX 1660 Ti: NYC takes minutes, Gowalla several hours. So lambda_cl is tuned on NYC validation
# for every contrastive model (SGL, SimGCL, ours), Gowalla uses the default 0.1, and Gowalla ablations
# use seed 0 only.
param([string[]]$Datasets = @("nyc", "gowalla"))
$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"
$lambdas = @(0.05, 0.1, 0.2)
New-Item -ItemType Directory -Force logs | Out-Null

function Run($model, $dataset, $seed, $tag, $extra) {
    if (Test-Path "results\$dataset\${tag}_seed$seed.json") { return }
    Write-Host "== $tag / $dataset / seed $seed  $(Get-Date -Format HH:mm)"
    $cmd = @("train.py", "--model", $model, "--dataset", $dataset, "--seed", $seed, "--tag", $tag)
    if ($extra) { $cmd += @("--set") + $extra }
    if ($tag -eq "st_adagcl" -and $seed -eq 0) { $cmd += "--save-emb" }
    # cmd does the redirect: plain-text logs, and stderr warnings can't trip $ErrorActionPreference
    cmd /c "$py $($cmd -join ' ') > logs\${dataset}_${tag}_seed$seed.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "failed: $tag $dataset $seed (see logs)" }
}

function BestLambda($model, $dataset) {
    # lambda with the best validation NDCG@20 in the seed-0 sweep
    $best = $lambdas | Sort-Object -Descending {
        (Get-Content "results\$dataset\${model}_lam${_}_seed0.json" -Raw | ConvertFrom-Json).'best_val_NDCG@20'
    } | Select-Object -First 1
    return $best
}

foreach ($ds in $Datasets) {
    $lam = @{ "sgl" = 0.1; "simgcl" = 0.1; "st_adagcl" = 0.1 }
    if ($ds -eq "nyc") {
        foreach ($m in $lam.Keys.Clone()) {
            foreach ($l in $lambdas) { Run $m $ds 0 "${m}_lam$l" @("lambda_cl=$l") }
            $lam[$m] = BestLambda $m $ds
        }
        Write-Host "selected lambda_cl on $ds : $($lam | ConvertTo-Json -Compress)"
    }
    foreach ($seed in 0, 1, 2) {
        Run "mostpop" $ds $seed "mostpop" $null
        foreach ($m in @("mf", "lightgcn")) { Run $m $ds $seed $m $null }
        foreach ($m in @("sgl", "simgcl", "st_adagcl")) { Run $m $ds $seed $m @("lambda_cl=$($lam[$m])") }
        if ($ds -eq "nyc" -or $seed -eq 0) {
            $l = $lam["st_adagcl"]
            Run "st_adagcl" $ds $seed "st_adagcl_nocl" @("lambda_cl=0")
            Run "st_adagcl" $ds $seed "st_adagcl_nodenoise" @("lambda_cl=$l", "denoise=false")
            Run "st_adagcl" $ds $seed "st_adagcl_notime" @("lambda_cl=$l", "time=false")
        }
    }
}

& $py make_tables.py
