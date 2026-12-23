<# Use the same WPS print engine as the separate chapter 2.
   Supply the documents runtime's python.exe. #>
param(
    [Parameter(Mandatory = $true)][string]$DocumentPython,
    [string]$Directory = "$PSScriptRoot/../../runs/thesis_text"
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath (Join-Path $Directory 'text.docx')).Path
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
$env:PYTHONIOENCODING = 'utf8:replace'
if ((Split-Path -Leaf $Directory) -eq 'thesis_bound') {
    & $DocumentPython "$PSScriptRoot/assemble.py" --verify
    if ($LASTEXITCODE -ne 0) { throw 'Bound pagination check failed' }
    return
}
@'
import json
from hashlib import sha256
from pathlib import Path
import re
import sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
import pypdf

pdf = Path(sys.argv[1])
pages = pypdf.PdfReader(pdf).pages
meta = json.loads(pdf.with_suffix(".json").read_text(encoding="utf8"))
if meta["document"] != sha256(pdf.with_suffix(".docx").read_bytes()).hexdigest():
    raise ValueError("Unexpected Word source")
meta["pages"] = len(pages)
meta["pdf"] = sha256(pdf.read_bytes()).hexdigest()
printed = []
for i,page in enumerate(pages, 1):
    text = page.extract_text().replace("\n","").encode("utf-16","surrogatepass").decode("utf-16","replace")
    printed.append(re.sub(r"\s+","",text))
    print(i,len(text),text[:26],text[-24:])
    if not text.strip() or not (pdf.parent/f"page-{i:0{len(str(len(pages)))}}.png").exists():
        raise ValueError("Empty or missing page")
doc = Document(pdf.with_suffix(".docx"))
captions = [p.text for p in doc.paragraphs if p.alignment == WD_ALIGN_PARAGRAPH.CENTER
            and re.match(r"^[图表]\s*\d+\.\d+[　 ]",p.text)]
if len(captions) != len(meta["table_labels"]) + meta["figures"]:
    raise ValueError("Missing figure or table caption")
labels = meta["chapters"] + captions
labels.extend(f"({n})" for n in meta["equations"])
meta["page_numbers"] = {}
for label in labels:
    matches = [i for i,p in enumerate(printed,1) if re.sub(r"\s+","",label) in p]
    if not matches:
        raise ValueError(f"Missing chapter heading, caption or equation number: {label}")
    meta["page_numbers"][label] = matches[0]
for label, table in zip((c for c in captions if c.startswith("表")), doc.tables, strict=True):
    page = printed[meta["page_numbers"][label]-1]
    # Native math objects can separate regular runs within one cell.
    if any(re.sub(r"\s+","",r.text) not in page for row in table.rows for c in row.cells
           for p in c.paragraphs for r in p.runs):
        raise ValueError(f"Table split or missing text: {label}")
pdf.with_suffix(".json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf8")
'@ | & $DocumentPython -B - $target
if ($LASTEXITCODE -ne 0) { throw 'PDF pagination check failed' }
