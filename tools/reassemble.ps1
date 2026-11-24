# 把 Release 里下载的分片合并回原始文件
# 用法示例：
#   .\reassemble.ps1 -Stem imagenet-vgg-m-128.mat -PartDir . -OutDir .
#   .\reassemble.ps1 -Stem ml-homework-three-full-package.zip -PartDir . -OutDir .

param(
    [Parameter(Mandatory = $true)][string]$Stem,
    [string]$PartDir = ".",
    [string]$OutDir  = "."
)

$escaped = [regex]::Escape($Stem)
$parts = Get-ChildItem -LiteralPath $PartDir -File |
         Where-Object { $_.Name -match "^$escaped\.part\d+$" } |
         Sort-Object Name

if (-not $parts) {
    throw "在 '$PartDir' 里没有找到 $Stem.partNN 分片，请先把 Release 附件全部下载到该目录。"
}

$outFile = Join-Path $OutDir $Stem
$fs = [System.IO.File]::Create($outFile)
try {
    foreach ($p in $parts) {
        $in = [System.IO.File]::OpenRead($p.FullName)
        try { $in.CopyTo($fs) } finally { $in.Close() }
    }
}
finally { $fs.Close() }

$info = Get-Item -LiteralPath $outFile
$hash = (Get-FileHash -LiteralPath $outFile -Algorithm SHA256).Hash
Write-Host ("合并完成：{0}" -f $info.FullName)
Write-Host ("大小：{0:N0} 字节" -f $info.Length)
Write-Host ("SHA256：{0}" -f $hash)
Write-Host "提示：用 'Get-FileHash <文件> -Algorithm SHA256' 与原始值比对即可确认无损。"
