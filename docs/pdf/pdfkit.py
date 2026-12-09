"""Small reportlab helpers shared by the report and the five task-explanation PDFs."""
from __future__ import annotations

import os
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

INK, MUTED, ACCENT, RULE = colors.HexColor('#111827'), colors.HexColor('#6b7280'), colors.HexColor('#1d4ed8'), colors.HexColor('#d1d5db')
_base = getSampleStyleSheet()
STYLES = {
    'title': ParagraphStyle('title', parent=_base['Title'], fontSize=24, leading=28, textColor=INK, alignment=TA_LEFT, spaceAfter=6),
    'subtitle': ParagraphStyle('subtitle', parent=_base['Normal'], fontSize=12, leading=16, textColor=MUTED, spaceAfter=14),
    'h1': ParagraphStyle('h1', parent=_base['Heading1'], fontSize=16, leading=20, textColor=ACCENT, spaceBefore=14, spaceAfter=6, keepWithNext=1),
    'h2': ParagraphStyle('h2', parent=_base['Heading2'], fontSize=12.5, leading=16, textColor=INK, spaceBefore=10, spaceAfter=4, keepWithNext=1),
    'body': ParagraphStyle('body', parent=_base['BodyText'], fontSize=10, leading=14.2, textColor=INK, spaceAfter=6),
    'small': ParagraphStyle('small', parent=_base['BodyText'], fontSize=8.5, leading=11.5, textColor=MUTED),
    'cell': ParagraphStyle('cell', parent=_base['BodyText'], fontSize=8.6, leading=11.2, textColor=INK),
    'cellb': ParagraphStyle('cellb', parent=_base['BodyText'], fontSize=8.6, leading=11.2, textColor=colors.white, fontName='Helvetica-Bold'),
    'bullet': ParagraphStyle('bullet', parent=_base['BodyText'], fontSize=10, leading=14, leftIndent=14, bulletIndent=2, spaceAfter=2),
    'callout': ParagraphStyle('callout', parent=_base['BodyText'], fontSize=9.6, leading=13.6, textColor=INK, backColor=colors.HexColor('#eff6ff'),
                              borderColor=colors.HexColor('#bfdbfe'), borderWidth=0.8, borderPadding=7, spaceBefore=4, spaceAfter=10),
    'warn': ParagraphStyle('warn', parent=_base['BodyText'], fontSize=9.6, leading=13.6, textColor=INK, backColor=colors.HexColor('#fff7ed'),
                           borderColor=colors.HexColor('#fdba74'), borderWidth=0.8, borderPadding=7, spaceBefore=4, spaceAfter=10),
    'code': ParagraphStyle('code', fontName='Courier', fontSize=8, leading=10.2, backColor=colors.HexColor('#f3f4f6'),
                           borderPadding=5, leftIndent=4, spaceAfter=8),
}
PAGE_W = A4[0] - 4 * cm


def esc(text):
    return escape(str(text))


class Doc:
    def __init__(self, path, title, footer):
        self.path, self.title, self.footer, self.story = str(path), title, footer, []

    # ---- content
    def h1(self, text):
        self.story.append(Paragraph(esc(text), STYLES['h1']))

    def h2(self, text):
        self.story.append(Paragraph(esc(text), STYLES['h2']))

    def p(self, text, style='body'):
        """text may contain <b>, <i>, <font> tags; escape data yourself with esc()."""
        self.story.append(Paragraph(text, STYLES[style]))

    def begin_group(self):
        self._group = len(self.story)

    def end_group(self):
        """Keep everything added since begin_group() on one page (when it fits)."""
        items = self.story[self._group:]
        del self.story[self._group:]
        self.story.append(KeepTogether(items))

    def callout(self, text, kind='callout'):
        self.story.append(Paragraph(text, STYLES[kind]))

    def bullets(self, items):
        for item in items:
            self.story.append(Paragraph(item, STYLES['bullet'], bulletText='•'))
        self.story.append(Spacer(1, 4))

    def code(self, text):
        self.story.append(Preformatted(text.strip('\n'), STYLES['code']))

    def table(self, header, rows, widths=None, align_right_from=None):
        data = [[Paragraph(esc(h), STYLES['cellb']) for h in header]]
        for row in rows:
            data.append([c if not isinstance(c, str) else Paragraph(c if '<' in c else esc(c), STYLES['cell']) for c in row])
        total = PAGE_W
        widths = [w * total for w in widths] if widths else [total / len(header)] * len(header)
        t = Table(data, colWidths=widths, repeatRows=1)
        style = [('BACKGROUND', (0, 0), (-1, 0), ACCENT), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                 ('GRID', (0, 0), (-1, -1), 0.4, RULE), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f9fafb')]),
                 ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
                 ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]
        t.setStyle(TableStyle(style))
        self.story.append(t)
        self.story.append(Spacer(1, 8))

    def image(self, path, width=None, caption=None, max_height=None):
        from reportlab.lib.utils import ImageReader
        w, h = ImageReader(path).getSize()
        width = width or PAGE_W
        height = width * h / w
        if max_height and height > max_height:
            width, height = width * max_height / height, max_height
        parts = [Image(path, width=width, height=height)]
        if caption:
            parts.append(Paragraph(esc(caption), STYLES['small']))
        parts.append(Spacer(1, 8))
        self.story.append(KeepTogether(parts))

    def page_break(self):
        self.story.append(PageBreak())

    def spacer(self, h=8):
        self.story.append(Spacer(1, h))

    # ---- output
    def build(self):
        def decorate(canvas, doc):
            canvas.saveState()
            canvas.setFont('Helvetica', 8)
            canvas.setFillColor(MUTED)
            canvas.drawString(2 * cm, 1.2 * cm, self.footer)
            canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f'Page {doc.page}')
            canvas.restoreState()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        SimpleDocTemplate(self.path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                          title=self.title, author='KBAI project').build(self.story, onFirstPage=decorate, onLaterPages=decorate)
        return self.path
