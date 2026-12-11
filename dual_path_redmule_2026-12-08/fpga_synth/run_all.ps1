# Runs every variant of synth.tcl, three Vivado processes at a time, and waits for all.
# usage: powershell -File run_all.ps1
$vivado = "C:\Workdir\Programs\AMD\2025.2.1\Vivado\bin\vivado.bat"
$root   = Split-Path -Parent $MyInvocation.MyCommand.Path
$jobs = @()
foreach ($v in 'unit_full', 'unit_16', 'unit_int', 'ce_fp16', 'ce_dual') {
  foreach ($d in 'on', 'off') { $jobs += ,@($v, $d) }
}
$running = @()
foreach ($j in $jobs) {
  while (($running | Where-Object { -not $_.HasExited }).Count -ge 3) { Start-Sleep -Seconds 5 }
  $dir = Join-Path $root ("runs\{0}_dsp{1}" -f $j[0], $j[1])
  New-Item -ItemType Directory -Force $dir | Out-Null
  $vargs = @('-mode', 'batch', '-nojournal', '-log', (Join-Path $dir 'vivado.log'),
             '-source', (Join-Path $root 'synth.tcl'), '-tclargs', $j[0], $j[1])
  $running += Start-Process -FilePath $vivado -ArgumentList $vargs -WorkingDirectory $dir `
                            -WindowStyle Hidden -PassThru
  Write-Output ("started {0} dsp {1}" -f $j[0], $j[1])
}
$running | ForEach-Object { $_.WaitForExit() }
Write-Output "all runs finished"
