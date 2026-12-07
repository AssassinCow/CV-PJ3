$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$state = Join-Path $root 'research/architecture_methods_v1_20261126/test_distribution_all_epochs'
$summary = @(Import-Csv -LiteralPath (Join-Path $state 'distribution_summary.csv'))
$template = @(Import-Csv -LiteralPath (Join-Path $root 'data/versions/ai_detection_20261125/sample_submission.csv'))
$checked = [System.Collections.Generic.List[object]]::new()
foreach ($method in @('MR', 'FR')) {
    $selected = @($summary | Where-Object { $_.method -eq $method } | Sort-Object { [int]$_.epoch })
    if ($selected.Count -ne 40) { throw "Missing epochs: $method" }
    $previous = $null
    foreach ($record in $selected) {
        $epoch = [int]$record.epoch
        $path = Join-Path $state ('{0}/epoch{1:D3}/test_predictions.csv' -f $method, $epoch)
        $rows = @(Import-Csv -LiteralPath $path)
        if ($rows.Count -ne 1000 -or @($rows.image_id | Select-Object -Unique).Count -ne 1000) {
            throw "Image count mismatch: $method epoch$epoch"
        }
        $ai = 0
        $probabilitySum = 0.0
        $changed = 0
        $realToAI = 0
        $AIToReal = 0
        for ($index = 0; $index -lt 1000; $index++) {
            $row = $rows[$index]
            if ($row.image_id -ne $template[$index].image_id -or [int]$row.label -ne -1) {
                throw 'ID order or unlabeled role mismatch'
            }
            $prediction = [int]([double]$row.logit -ge 0)
            if ($prediction -ne [int]$row.prediction) { throw 'Threshold mismatch' }
            $ai += $prediction
            $probabilitySum += [double]$row.probability
            if ($null -ne $previous -and $prediction -ne [int]$previous[$index].prediction) {
                $changed++
                if ($prediction -eq 1) { $realToAI++ } else { $AIToReal++ }
            }
        }
        if ($ai -ne [int]$record.predicted_AI -or 1000 - $ai -ne [int]$record.predicted_real) {
            throw 'Summary class count mismatch'
        }
        if ([math]::Abs($probabilitySum / 1000 - [double]$record.mean_AI_probability) -gt 1e-12) {
            throw 'Mean probability mismatch'
        }
        if ($null -ne $previous) {
            if ($changed -ne [int]$record.flips_vs_previous_epoch -or $realToAI -ne [int]$record.real_to_AI -or
                $AIToReal -ne [int]$record.AI_to_real -or [int]$record.previous_epoch -ne $epoch - 1) {
                throw 'Adjacent flip recount mismatch'
            }
        }
        $previous = $rows
        $checked.Add([pscustomobject]@{method = $method; epoch = $epoch; images = 1000; AI = $ai; passed = $true})
    }
}
$receipt = [pscustomobject]@{passed = $true; models = $checked.Count; predictions = 80000;
    independent_method = 'PowerShell CSV recount of IDs, threshold, counts, mean probability and adjacent flips';
    checked = @($checked)}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $state 'independent_count_review.json') -Encoding utf8
[pscustomobject]@{passed = $true; model_epochs = $checked.Count; predictions = 80000} | ConvertTo-Json
