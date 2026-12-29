from pathlib import Path
import pypdfium2 as pdf
from PIL import Image
import re
base=Path(__file__).parent/'rev'
for lang in ['ZH-TW','EN']:
 d=pdf.PdfDocument(base/(lang+'.pdf'))
 sheet=Image.new('RGB',(7*212,302*2),'#bbb')
 for i,p in enumerate(d):
  t=p.get_textpage().get_text_range().replace('\r\n',' ')
  print(i+1,t[:22],t[-20:])
  im=p.render(scale=1.5).to_pil()
  im.save(base/f'{lang}{i+1}.png')
  im.thumbnail((210,300));sheet.paste(im,(i%7*212,i//7*302))
 sheet.save(base/(lang+'.jpg'))
