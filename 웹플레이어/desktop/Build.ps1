param([Parameter(Mandatory)][string]$Runtime)
$ErrorActionPreference = 'Stop'
$ui = Join-Path (Resolve-Path -LiteralPath $Runtime).Path 'ui'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
# Explorer propagates the download zone to DLLs extracted from a ZIP.
# Bundle the two managed dependencies at build time. The native loader stays in ui.
$refs = foreach ($name in 'Microsoft.Web.WebView2.Core','Microsoft.Web.WebView2.WinForms') {
    $dll = Join-Path $ui "$name.dll"
    "/r:$dll"
    "/resource:$dll,$name.dll"
}
& $compiler /nologo /target:winexe /platform:x64 /codepage:65001 /optimize+ /r:System.Windows.Forms.dll /r:System.Drawing.dll @refs "/win32icon:$PSScriptRoot\Lumi.ico" "/out:$PSScriptRoot\LUMI.exe" "$PSScriptRoot\Lumi.cs"
if ($LASTEXITCODE -ne 0) { throw 'Compilation failed' }
