param(
    [Parameter(Mandatory=$true)][string]$Plan,
    [ValidateSet('Archive','Restore')][string]$Action = 'Archive',
    [string]$RelativePath = ''
)

$ErrorActionPreference = 'Stop'
$archivePlan = Get-Content -LiteralPath $Plan -Raw -Encoding utf8 | ConvertFrom-Json
$repositoryRoot = [IO.Path]::GetFullPath($archivePlan.repository_root).TrimEnd('\')
$archiveRoot = [IO.Path]::GetFullPath($archivePlan.archive_root).TrimEnd('\')
$allowedArchiveRoot = [IO.Path]::GetFullPath('E:\tmp').TrimEnd('\')
if (-not $archiveRoot.StartsWith($allowedArchiveRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Archive target must stay inside E:\tmp' }
if ($repositoryRoot -ne [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot)).TrimEnd('\')) { throw 'Plan repository differs from script repository' }
$payloadRoot = Join-Path $archiveRoot 'payload'
$privateRoot = Join-Path $repositoryRoot '.maintenance'
$statusPath = Join-Path $privateRoot 'cleanup_status.json'
$progressPath = Join-Path $archiveRoot 'progress.jsonl'
$receiptPath = Join-Path $archiveRoot 'file_receipts.jsonl'
$encoding = [Text.UTF8Encoding]::new($false)
New-Item -ItemType Directory -Path $archiveRoot -Force | Out-Null
Copy-Item -LiteralPath $Plan -Destination (Join-Path $archiveRoot 'cleanup_plan.json') -Force

function Resolve-UnderRoot([string]$Base, [string]$Relative) {
    $resolved = [IO.Path]::GetFullPath((Join-Path $Base $Relative))
    if (-not $resolved.StartsWith($Base + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Path escaped root: $Relative" }
    return $resolved
}

function Write-State([string]$Phase, [string]$Relative, [int]$Completed, [long]$VerifiedBytes) {
    $state = @{phase=$Phase;relative_path=$Relative;completed_units=$Completed;total_units=$archivePlan.items.Count;verified_bytes=$VerifiedBytes;total_bytes=$archivePlan.bytes;action=$Action;at=[DateTimeOffset]::Now.ToString('o')}
    $line = $state | ConvertTo-Json -Compress
    [IO.File]::WriteAllText($statusPath, $line, $encoding)
    [IO.File]::AppendAllText($progressPath, $line + "`n", $encoding)
}

if ($Action -eq 'Restore') {
    if (-not $RelativePath) { throw 'Restore requires a single relative path from the plan' }
    $archiveItem = @($archivePlan.items | Where-Object { $_.relative_path -eq $RelativePath })
    if ($archiveItem.Count -ne 1) { throw 'Relative path is not a unique archived unit' }
    $restoredSource = Resolve-UnderRoot $payloadRoot $RelativePath
    $restoredTarget = Resolve-UnderRoot $repositoryRoot $RelativePath
    if (Test-Path -LiteralPath $restoredTarget) { throw 'Refusing to overwrite an existing repository path' }
    if (-not (Test-Path -LiteralPath $restoredSource)) { throw 'Archived source does not exist' }
    $expectedFiles = Get-Content -LiteralPath $receiptPath | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.unit -eq $RelativePath }
    foreach ($record in $expectedFiles) {
        $candidate = Resolve-UnderRoot $payloadRoot $record.relative_path
        if ((Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash -ne $record.sha256) { throw "Archived content hash differs: $($record.relative_path)" }
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $restoredTarget) -Force | Out-Null
    Move-Item -LiteralPath $restoredSource -Destination $restoredTarget
    foreach ($record in $expectedFiles) {
        $candidate = Resolve-UnderRoot $repositoryRoot $record.relative_path
        if ((Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash -ne $record.sha256) { throw "Restored content hash differs: $($record.relative_path)" }
    }
    Write-State 'restored' $RelativePath 1 $archiveItem[0].bytes
    Write-Output "Restored $RelativePath"
    exit
}

$completed = @{}
if (Test-Path -LiteralPath $progressPath) {
    foreach ($line in Get-Content -LiteralPath $progressPath) {
        $record = $line | ConvertFrom-Json
        if ($record.action -eq 'Archive' -and $record.phase -eq 'verified') { $completed[$record.relative_path] = $true }
    }
}
$completedCount = 0
$verifiedBytes = 0L
foreach ($item in $archivePlan.items) {
    if ($completed.ContainsKey($item.relative_path)) {
        $completedCount += 1
        $verifiedBytes += $item.bytes
        continue
    }
    $source = Resolve-UnderRoot $repositoryRoot $item.relative_path
    $target = Resolve-UnderRoot $payloadRoot $item.relative_path
    $recoverCompletedMove = $false
    if ((Test-Path -LiteralPath $source) -and (Test-Path -LiteralPath $target)) {
        $remainingFiles = @(Get-ChildItem -LiteralPath $source -Recurse -File -Force -ErrorAction SilentlyContinue)
        if ($remainingFiles.Count -gt 0) { throw "Both source and target contain files; inspect interrupted move: $($item.relative_path)" }
        $recoverCompletedMove = $true
        $links = @(Get-ChildItem -LiteralPath $source -Recurse -Directory -Force -ErrorAction SilentlyContinue | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint } | Select-Object FullName,LinkType,Target)
        if ($links.Count) { $links | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $archiveRoot 'obsolete_runtime_junction.json') -Encoding utf8 }
    }
    $existingReceipts = @()
    if ($recoverCompletedMove -or -not (Test-Path -LiteralPath $source)) {
        if (-not (Test-Path -LiteralPath $target)) { throw "Both source and archive are absent: $($item.relative_path)" }
        $existingReceipts = @(Get-Content -LiteralPath $receiptPath | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.unit -eq $item.relative_path })
        if ($existingReceipts.Count -ne $item.files) { throw 'Interrupted move has no complete pre-move receipt' }
    } else {
        $sourceItem = Get-Item -LiteralPath $source -Force
        if ($sourceItem.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refusing to move a reparse point: $source" }
        $members = if ($sourceItem.PSIsContainer) { @(Get-ChildItem -LiteralPath $source -Recurse -File -Force) } else { @($sourceItem) }
        if ($members.Count -ne $item.files) { throw "Inventory count changed: $($item.relative_path)" }
        Write-State 'hashing_before_move' $item.relative_path $completedCount $verifiedBytes
        foreach ($member in $members) {
            $relative = $member.FullName.Substring($repositoryRoot.Length + 1).Replace('\','/')
            if ($archivePlan.protected -contains $relative) { throw "Protected asset entered archive plan: $relative" }
            $record = @{unit=$item.relative_path;relative_path=$relative;bytes=$member.Length;sha256=(Get-FileHash -LiteralPath $member.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
            $existingReceipts += $record
            [IO.File]::AppendAllText($receiptPath, ($record | ConvertTo-Json -Compress) + "`n", $encoding)
        }
        New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
        Write-State 'moving' $item.relative_path $completedCount $verifiedBytes
        Move-Item -LiteralPath $source -Destination $target
    }
    Write-State 'verifying_archive' $item.relative_path $completedCount $verifiedBytes
    foreach ($record in $existingReceipts) {
        $candidate = Resolve-UnderRoot $payloadRoot $record.relative_path
        if ((Get-Item -LiteralPath $candidate).Length -ne $record.bytes) { throw "Archived file size differs: $($record.relative_path)" }
        if ((Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash.ToLowerInvariant() -ne $record.sha256) { throw "Archived file hash differs: $($record.relative_path)" }
    }
    $completedCount += 1
    $verifiedBytes += $item.bytes
    Write-State 'verified' $item.relative_path $completedCount $verifiedBytes
    if ($item.bytes -gt 100MB) { Write-Output ("Verified {0} ({1:N2} GiB)" -f $item.relative_path,($item.bytes/1GB)) }
}
Write-State 'completed' '' $completedCount $verifiedBytes
Copy-Item -LiteralPath $statusPath -Destination (Join-Path $archiveRoot 'completion.json') -Force
Write-Output ("Archive complete: {0} units, {1:N2} GiB" -f $completedCount,($verifiedBytes/1GB))
