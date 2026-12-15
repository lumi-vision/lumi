param([Parameter(Mandatory)][string]$Runtime)
$ErrorActionPreference = 'Stop'
$ui = Join-Path (Resolve-Path -LiteralPath $Runtime).Path 'ui'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $compiler /nologo /target:winexe /platform:x64 /codepage:65001 /optimize+ /r:System.Windows.Forms.dll /r:System.Drawing.dll "/r:$ui\Microsoft.Web.WebView2.Core.dll" "/r:$ui\Microsoft.Web.WebView2.WinForms.dll" "/win32icon:$PSScriptRoot\Lumi.ico" "/out:$PSScriptRoot\LUMI.exe" "$PSScriptRoot\Lumi.cs"
if ($LASTEXITCODE -ne 0) { throw 'Compilation failed' }
