from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement as X
from docx.oxml.ns import qn
from pathlib import Path
import re,shutil
out=Path(__file__).parent/'rev'
out.mkdir(exist_ok=True)
def el(parent,name,**attrs):
 e=X('w:'+name)
 for k,v in attrs.items():e.set(qn('w:'+k),str(v))
 parent.append(e)
 return e
def style(t,widths,num=(),accent=-1,size=10):
 t.autofit=False;t.alignment=1
 pr=t._tbl.tblPr
 for n in ['tblBorders','tblCellMar','tblW']:
  for e in pr.findall(qn('w:'+n)):pr.remove(e)
 el(pr,'tblW',w=9000,type='dxa')
 b=el(pr,'tblBorders')
 for side in ['top','bottom','insideH','insideV','left','right']:el(b,side,val='single',sz=4,color='CBD8DF' if side!='insideV' else 'E2E9ED')
 mar=el(pr,'tblCellMar')
 for side in ['top','bottom','left','right']:el(mar,side,w=62 if len(widths)<6 else 36,type='dxa')
 for col,x in zip(t.columns,widths):col.width=Cm(x)
 for i,row in enumerate(t.rows):
  row.height=None
  rp=row._tr.get_or_add_trPr()
  el(rp,'cantSplit')
  if not i:el(rp,'tblHeader')
  for j,c in enumerate(row.cells):
   c.width=Cm(widths[j]);c.vertical_alignment=1
   cp=c._tc.get_or_add_tcPr()
   for s in cp.findall(qn('w:shd')):cp.remove(s)
   el(cp,'shd',fill='23465D' if not i else 'D9EEE9' if i==accent else 'F1F5F8' if i%2==0 else 'FFFFFF')
   for p in c.paragraphs:
    p.style='Normal';f=p.paragraph_format;f.first_line_indent=f.left_indent=f.right_indent=Pt(0);f.space_before=f.space_after=Pt(0);f.line_spacing=1.06;f.keep_with_next=(i==0);p.alignment=2 if j in num else 0
    for r in p.runs:
     r.font.name='Times New Roman';r.font.size=Pt(size);r.bold=i in [0,accent];r.font.color.rgb=RGBColor.from_string('FFFFFF' if not i else '0C514D' if i==accent else '182D3B')
     r._r.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'新細明體')
def caption(p,s):
 p.text=s;p.alignment=0;f=p.paragraph_format;f.first_line_indent=Pt(0);f.keep_with_next=True;f.space_before=Pt(7);f.space_after=Pt(4)
 r=p.runs[0];r.bold=True;r.font.size=Pt(10.5);r.font.color.rgb=RGBColor.from_string('23465D')
def add(p,title,rows,widths,num=()):
 caption(p,title)
 t=d.add_table(rows=0,cols=len(widths));p._p.addnext(t._tbl)
 for row in rows:
  for c,s in zip(t.add_row().cells,row):c.text=s
 style(t,widths,num)
 return t
for lang in ['ZH-TW','EN']:
 src=next(Path('final_report').glob('Video*'+lang+'.docx'))
 orig=out/('original_'+lang+'.docx')
 if not orig.exists():shutil.copy2(src,orig)
 d=Document(orig);P=d.paragraphs;T=d.tables
 def L(a,b):return a if lang=='ZH-TW' else b
 for i in [71,72,74,80,83,86,87]:
  for r in P[i].runs:
   if re.search(r'(表 |Table )[2-5]',r.text):r.text=re.sub(r'(表 |Table )([2-5])',lambda m:m[1]+str(int(m[2])+3),r.text)
 for i in [63,72,74,83,87,109]:caption(P[i],P[i].text)
 for i in [52,76,78,81,89]:P[i].paragraph_format.keep_with_next=True
 for i in [53,77,79,82,90]:
  p=P[i];p.paragraph_format.keep_together=True;p.paragraph_format.keep_with_next=False
  for r in p.runs:r.font.size=Pt(10)
 for i in [65,70]:P[i].paragraph_format.page_break_before=True
 add(P[66],L('表 2. 硬體、軟體與模型版本','Table 2. Hardware, software and model versions'),[
 L(['項目','實驗設定'],['Component','Configuration']),
 [L('運算平台','Platform'),'WSL2, Ubuntu 24.04.4 LTS, AMD Ryzen 9 9950X3D'],
 ['GPU','NVIDIA GeForce RTX 5090, 32 GB (sm_120), driver 610.88'],
 [L('運算環境','Runtime'),'PyTorch 2.11.0+cu128, CUDA Toolkit 12.8.93 (user space), NumPy 1.26.4'],
 [L('渲染與體素化','Rendering and voxelization'),'gsplat 1.5.3, torch-scatter 2.1.2+pt211cu128 (overlay)'],
 ['NoPo4D', 'Commit b9fd9bb1, Hugging Face bralani01/nopo4d (21791fbf)']],[4.1,11.8])
 add(P[67],L('表 3. N3DV v1.0 各場景的輸入相機與缺失編號（測試相機均為 cam00）','Table 3. Camera split by N3DV v1.0 scene. All scenes reserve cam00 for testing.'),[
 L(['場景','影片數','輸入相機編號','缺失編號'],['Scene','Videos','Input camera IDs','Missing IDs']),
 ['coffee_martini','18','01, 07, 13, 20','03, 15, 17'],['cut_roasted_beef','20','01, 08, 14, 20','04'],['flame_steak','21','01, 07, 14, 20','—']],[4.6,2.1,5.2,4],[1])
 P[68].text=L('N3DV（CC BY-NC 4.0）[6] 的三個場景都在同一間廚房拍攝。我們排除開發範例 cook_spinach，在每個場景的 300 幀中，於 10%、30%、50%、70%、90% 處各取連續 4 幀，共 15 段，彼此不重疊。','We excluded the development scene cook_spinach from N3DV [6] (CC BY-NC 4.0). In each of three scenes filmed in the same kitchen, we sampled four consecutive frames at 10%, 30%, 50%, 70% and 90% of the 300-frame sequence. This yielded 15 non-overlapping clips.')
 def para(i,s):
  p=P[i].insert_paragraph_before(s);p.paragraph_format.space_before=Pt(5);p.paragraph_format.space_after=Pt(4);return p
 para(69,L('原始影像（2028 × 2704）經中心裁切為 2028 × 2028，再縮放至 448 × 448。渲染器使用像素單位，故採用經投影測試驗證的 test_K_cal，令 fx = fy = f × 448/2028、cx = cy = 224。僅用四支輸入相機的中心擬合 Umeyama Sim(3) [9]，再轉換 cam00 的姿態。pred_K_mean 僅用於敏感度分析。','We center-cropped each 2028 × 2704 frame to 2028 × 2028 and resized it to 448 × 448. The renderer uses pixel coordinates. A projection test verified test_K_cal with fx = fy = f × 448/2028 and cx = cy = 224. We fitted Umeyama Sim(3) [9] using only the four input camera centers and applied it to cam00. We used pred_K_mean only for sensitivity analysis.'))
 para(69,L('首段測試中，以全黑影像替換 cam00 真值後，相機姿態與剪枝索引不變。高斯參數與渲染像素的最大絕對差分別為 1.79 × 10⁻⁷ 與 5.82 × 10⁻⁵，PSNR 則由 14.3239 降至 4.8490 dB。此檢查僅涵蓋首段。','Replacing the first clip’s cam00 reference with black frames left the poses and selected indices unchanged. Maximum absolute differences were 1.79 × 10⁻⁷ for Gaussian parameters and 5.82 × 10⁻⁵ for rendered pixels. PSNR fell from 14.3239 to 4.8490 dB. This check covered only the first clip.'))
 add(P[69],L('表 4. 評估指標、參考影像與量測方式','Table 4. Metrics, reference images and measurement protocol'),L([
 ['指標','量測與判讀'],['GT PSNR ↑、SSIM ↑ [7]、LPIPS ↓ [8]','以 cam00 真值影像為參考，像素範圍為 [0, 1]。LPIPS 採 AlexNet。'],['動態 GT PSNR ↑','由相鄰真值幀差建立遮罩（閾值 0.04，覆蓋率 0.05%–1.21%），僅用於評分。'],['Fid PSNR ↑','以未剪渲染為參考。自比的 100 dB 為上限值，故以破折號表示。'],['渲染速度與顯存','交錯量測，暖機 5 次，以 CUDA Events 同步計時 20 次。釋放暫存與未剪張量後，分別記錄已配置與保留顯存峰值。'],['回本幀數','單次剪枝耗時中位數除以每幀節省的渲染時間。']],[
 ['Metric','Measurement and interpretation'],['GT PSNR ↑, SSIM ↑ [7], LPIPS ↓ [8]','Compare with cam00 ground truth in [0, 1]. LPIPS uses AlexNet.'],['Dynamic GT PSNR ↑','Score only pixels selected by consecutive reference frame differences (threshold 0.04, coverage 0.05%–1.21%).'],['Fid PSNR ↑','Compare with the unpruned render. A dash replaces the 100 dB self-comparison cap.'],['Speed and memory','Interleave runs with 5 warm-ups and 20 synchronized CUDA Event measurements. Record peak allocated and reserved memory separately after releasing temporary and unpruned tensors.'],['Break-even frames','Divide median pruning time by the rendering time saved per frame.']]),[4.25,11.65])
 para(70,L('每段的兩種確定性方法各測一次，四種隨機方法各用 10 個配對種子（0–9），共 630 筆畫質紀錄。依序對種子、片段取平均，再對三個場景等權平均。另有 600 筆計時紀錄。','For each clip we ran two deterministic methods once and four stochastic methods with 10 paired seeds (0–9). We averaged 630 quality records first over seeds, then clips, then equally across scenes. Timing used 600 separate records.'))
 P[93].text=L('固定體素抽樣索引後，透明度補償使整體與動態區 PSNR 分別提高 0.172 與 0.389 dB。固定 β = 0.25 後，體素分層相對全域隨機抽樣只增加 0.019 dB。兩者的差距說明，主要畫質收益來自補償。動態區的改善方向也與開發集輸入重播相反。','With voxel sampling indices fixed, opacity compensation increased overall and dynamic PSNR by 0.172 and 0.389 dB. At fixed β = 0.25, voxel stratification added just 0.019 dB over global random sampling. Compensation therefore accounted for most of the quality gain. Its effect on dynamic regions reversed the trend observed in input-view replay.')
 add(P[94],L('表 9. 實驗限制及其對結果解讀的影響','Table 9. Limits on interpretation'),L([
 ['面向','已觀察的條件','解讀限制'],['基準畫質','未剪模型在 cam00 僅達 16.047 dB。','剪枝造成的額外損失為 0.762 dB，無法解釋基準本身的誤差。'],['場景與樣本','三個場景來自同一廚房（df = 2）。','信賴區間僅供探索，無法推論至其他環境。'],['視角與時間','單一保留視角，每段 4 幀。動態遮罩僅占 0.05%–1.21%。','動態評分僅涵蓋少量像素，仍需多視角與長片段驗證。'],['補償模型','僅調整基礎不透明度。','無法精確抵銷時間衰減與 opacity_sh 的影響。'],['參數範圍','正式評估固定剪枝率 30%，β 為 0 或 0.25。','其他剪枝率或較大 β 能否使損失降至 0.3 dB 以內仍待驗證。']],[
 ['Scope','Observed condition','Implication'],['Baseline','Unpruned cam00 PSNR was 16.047 dB.','Pruning accounts for the additional 0.762 dB loss only.'],['Scenes','Three scenes share one kitchen (df = 2).','Intervals are exploratory. Other environments remain untested.'],['View and time','One held-out view, four frames per clip and 0.05%–1.21% mask coverage.','Dynamic scores cover few pixels. More views and longer sequences are needed.'],['Compensation','Only base opacity changes.','The correction cannot exactly invert temporal decay and opacity_sh.'],['Parameters','Phase 6C tested 30% pruning with β of 0 or 0.25.','Other ratios and larger β values remain untested against the 0.3 dB target.']]),[3,5.8,7.1])
 T[5].cell(3,2).text=L('節省 ≥ 15%','Save ≥ 15%')
 T[5].cell(4,1).text=L('損失 0.762 dB','0.762 dB loss')
 T[5].cell(4,2).text='≤ 0.300 dB'
 for j,v in enumerate(L(['方法（樣本數）','GT\nPSNR','Δ GT','動態\nGT','SSIM ↑','LPIPS ↓','Fid\nPSNR','動態\nFid'],['Method (samples)','GT\nPSNR','Δ GT','Dyn.\nGT','SSIM ↑','LPIPS ↓','Fid\nPSNR','Dyn.\nFid'])):T[3].cell(0,j).text=v
 for i,widths,nums,a,sz in [(2,[1.7,11,3.2],[], -1,10),(3,[4.25,1.65,1.7,1.6,1.75,1.8,1.65,1.5],range(1,8),2,9.5),(4,[3.5,1.7,2.3,2.2,2,2,2.2],range(1,7),-1,9.5),(5,[4.55,5.05,3.15,3.15],[], -1,10),(6,[5.5,5.2,5.2],[1,2],-1,10),(7,[3,6.7,6.2],[],-1,9.5)]:style(T[i],widths,nums,a,sz)
 for i,n in [(71,5),(72,5),(74,6),(80,7),(83,7),(86,8),(87,8)]:
  p=P[i];s=re.sub(r'(表\s*|Table\s*)[2-8]',lambda m:m[1]+str(n),p.text)
  if i in [72,74,83,87]:caption(p,s)
  elif s!=p.text:p.text=s
 for i in [65,70]:P[i].paragraph_format.page_break_before=False
 for i in [64,73,75,84,88,110]:
  p=P[i];p.paragraph_format.line_spacing=Pt(3);p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0)
 for i in [71,80,86,91,93]:P[i].paragraph_format.keep_together=True
 for i in [3,4,5,6,7]:
  t=T[i]
  for row in t.rows[:-1]:
   for c in row.cells:
    for p in c.paragraphs:p.paragraph_format.keep_with_next=True
 P[95].paragraph_format.keep_with_next=True
 if lang=='EN':
  P[92].paragraph_format.page_break_before=True
  P[97].paragraph_format.page_break_before=True
  P[108].paragraph_format.page_break_before=True
 for i in [98,99,100,101,102,103,104,105,106,107]:P[i].paragraph_format.keep_together=True
 for i in [65,70,85,92,95,97,108]:
  for r in P[i].runs:r.font.color.rgb=RGBColor.from_string('23465D')
 d.save(out/(lang+'.docx'))
