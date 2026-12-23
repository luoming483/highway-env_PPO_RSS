<# Render only the working copy. Supply the documents runtime's python.exe.
   Windows WPS hosts use the same renderer as the original 14-page manuscript. #>
param(
    [Parameter(Mandatory = $true)][string]$DocumentPython,
    [string]$Directory = "$PSScriptRoot/../../runs/thesis_chapter2_sync"
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath (Join-Path $Directory 'chapter.docx')).Path
$target = [IO.Path]::ChangeExtension($source,'pdf')
$runtime = Split-Path -Parent (Split-Path -Parent $DocumentPython)
$converter = Join-Path $runtime 'native/poppler/Library/bin/pdftoppm.exe'
if (-not (Test-Path -LiteralPath $converter)) { throw 'Missing document runtime Poppler renderer' }
$digest = (Get-FileHash -LiteralPath $source).Hash
$wps = New-Object -ComObject KWPS.Application
$own = (-not $wps.Visible -and $wps.Documents.Count -eq 0)
$file = $null
try {
    $file = $wps.Documents.Open($source, $false, $true, $false)
    $file.Repaginate()
    $file.ExportAsFixedFormat($target, 17)
} finally {
    if ($null -ne $file) { $file.Close(0) }
    if ($own -and $wps.Documents.Count -eq 0) { $wps.Quit() }
    $null = [System.Runtime.InteropServices.Marshal]::ReleaseComObject($wps)
}
if ((Get-FileHash -LiteralPath $source).Hash -ne $digest) { throw 'Rendered input changed' }
& $converter -png -r 100 $target (Join-Path $Directory 'page')
if ($LASTEXITCODE -ne 0) { throw 'Page rasterization failed' }
$env:PYTHONIOENCODING = 'utf8'
@'
import sys
from pathlib import Path
import pypdf

pdf = Path(sys.argv[1])
pages = pypdf.PdfReader(pdf).pages
for i,page in enumerate(pages, 1):
    text = page.extract_text().replace("\n","")
    print(i,len(text),text[:26],text[-24:])
    if len(text)<80 or not (pdf.parent/f"page-{i:02}.png").exists():
        raise ValueError("Short or missing page")
if len(pages)!=14:
    raise ValueError("Check pagination in the exported PDF")
'@ | & $DocumentPython -B - $target
if ($LASTEXITCODE -ne 0) { throw 'PDF pagination check failed' }
