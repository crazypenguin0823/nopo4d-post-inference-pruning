Set app = CreateObject("Word.Application")
app.Visible = False
app.DisplayAlerts = 0
For Each lang In Array("ZH-TW","EN")
 stem = "E:\VP\results\final_report_qa\rev\" & lang
 Set doc = app.Documents.Open(stem & ".docx",False,False,False)
 doc.Repaginate
 For Each toc In doc.TablesOfContents
  toc.UpdatePageNumbers
 Next
 doc.Save
 doc.ExportAsFixedFormat stem & ".pdf", 17
 WScript.Echo lang & " pages " & doc.ComputeStatistics(2) & " tables " & doc.Tables.Count
 doc.Close False
Next
app.Quit
