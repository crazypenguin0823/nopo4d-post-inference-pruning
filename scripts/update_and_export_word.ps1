$ErrorActionPreference = "Stop"
$pdfDir = "E:\VP\results\final_report_qa\pdf"
New-Item -ItemType Directory -Force -Path $pdfDir | Out-Null

$files = @(
  @{ docx = "E:\VP\final_report\Video_Process_Final_Project_ZH-TW.docx"; pdf = "$pdfDir\Video_Process_Final_Project_ZH-TW.pdf" },
  @{ docx = "E:\VP\final_report\Video_Process_Final_Project_EN.docx";    pdf = "$pdfDir\Video_Process_Final_Project_EN.pdf" }
)

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
  foreach ($item in $files) {
    Write-Host "Opening $($item.docx)..."
    $doc = $word.Documents.Open($item.docx)
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) {
      $toc.Update() | Out-Null
    }
    # Enforce Times New Roman (Latin) + 標楷體 (CJK) across EVERY style & range (including generated TOC!)
    foreach ($stName in @("Normal", "TOC 1", "TOC 2", "TOC 3", "Heading 1", "Heading 2", "Heading 3")) {
      try {
        $st = $doc.Styles.Item($stName)
        $st.Font.Name = "Times New Roman"
        $st.Font.NameAscii = "Times New Roman"
        $st.Font.NameOther = "Times New Roman"
        $st.Font.NameFarEast = "標楷體"
      } catch {}
    }
    $doc.Content.Font.NameAscii = "Times New Roman"
    $doc.Content.Font.NameOther = "Times New Roman"
    $doc.Content.Font.NameFarEast = "標楷體"
    $doc.Fields.Update() | Out-Null
    $pages = $doc.ComputeStatistics(2) # wdStatisticPages
    Write-Host "Pages: $pages"
    $doc.Save()
    $doc.SaveAs([ref]$item.pdf, [ref]17) # wdFormatPDF
    $doc.Close()
  }
} finally {
  $word.Quit()
}
Write-Host "ALL DONE!"
