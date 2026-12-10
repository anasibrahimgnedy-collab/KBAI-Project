"""Write the small upload files used to show the Knowledge Base error cases (needs reportlab, already a requirement).

    python docs/screenshots/make_case_fixtures.py /tmp/gui_fixtures

duplicate_of_library_services.txt  same content as a corpus file under another name  -> duplicate refused
empty.txt                          zero bytes                                         -> empty file refused
scanned_page.pdf                   a page with no text layer (stands in for a scan)   -> "may need OCR"
student_handbook_sample.pdf        a two-page PDF with a text layer                   -> indexed, with page numbers
notes.docx                         unsupported type                                   -> rejected by the uploader
"""
import shutil
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'gui_fixtures')
out.mkdir(parents=True, exist_ok=True)
corpus = Path(__file__).resolve().parents[2] / 'eval_data' / 'corpus'
shutil.copy(corpus / 'library_services.txt', out / 'duplicate_of_library_services.txt')
(out / 'empty.txt').write_bytes(b'')
c = canvas.Canvas(str(out / 'scanned_page.pdf'), pagesize=A4)
c.rect(60, 500, 400, 200, stroke=1, fill=0)          # drawn shapes only: no extractable text
c.showPage(); c.save()
c = canvas.Canvas(str(out / 'student_handbook_sample.pdf'), pagesize=A4)
for page, lines in enumerate([['Student Handbook (sample)', 'Page one explains the campus shuttle.',
                               'The shuttle runs every 20 minutes between 7:30 and 18:00 on weekdays.'],
                              ['Lost and found', 'Lost items are kept at the security office for 30 days.']], 1):
    y = 780
    for line in lines:
        c.drawString(72, y, line); y -= 22
    c.showPage()
c.save()
(out / 'notes.docx').write_bytes(b'PK\x03\x04 not a real document')
print('wrote', *sorted(p.name for p in out.iterdir()))
