from pathlib import Path
from docx import Document
import shutil
out=Path(__file__).parent/'rev'
for lang in ['ZH-TW','EN']:
 f=next(Path('final_report').glob('Video*'+lang+'.docx'))
 assert f.read_bytes()==(out/('original_'+lang+'.docx')).read_bytes()
 d=Document(out/(lang+'.docx'))
 assert len(d.inline_shapes)==5 and len(d.tables)==12
 assert all(x in '\n'.join(p.text for p in d.paragraphs) for x in ['615415026 陳澤平','615415159 王仁楷','614410166 范光輝'])
 for i,j in [(3,6),(4,7),(6,9)]:
  orig=Document(f).tables[i]
  assert [[c.text for c in row.cells] for row in orig.rows[1:]]==[[c.text for c in row.cells] for row in d.tables[j].rows[1:]]
 shutil.copyfile(out/(lang+'.docx'),f)
 assert f.read_bytes()==(out/(lang+'.docx')).read_bytes()
 print(f,'OK')
