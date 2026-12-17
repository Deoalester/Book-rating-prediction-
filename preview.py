"""Render a live, downloadable prediction card for the browser."""
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from matplotlib import get_data_path
from pathlib import Path

fields = [('title','Book title'),('authors','Author or contributors'),('publisher','Publisher'),
          ('language_code','Language code'),('year','Publication year'),('num_pages','Pages')]

def render(data,score=None):
    im=Image.new('RGB',(1280,720),'#f6f3eb')
    pen=ImageDraw.Draw(im)
    ink='#103f37'
    def label(x,y,s,size=22,color=ink,face='Sans'):
        font=ImageFont.truetype(str(Path(get_data_path())/'fonts'/'ttf'/f'DejaVu{face}.ttf'),size)
        pen.text((x,y),s,font=font,fill=color)
    label(64,40,'Folio.',36,face='Serif-Bold')
    label(889,55,'BOOK RATING PREDICTOR',19,face='Sans-Bold')
    pen.line((64,107,1216,107),'#c4cbbf',2)
    label(64,131,'How might readers rate this book?',45,face='Serif')
    pen.rounded_rectangle((64,222,730,660),22,'white')
    pen.rounded_rectangle((760,222,1216,660),22,ink)
    for i,(key,name) in enumerate(fields):
        x=98 if i<2 or i%2==0 else 408
        y=248+ (i if i<2 else 2+(i-2)//2)*99
        label(x,y,name,17,face='Sans-Bold')
        width=596 if i<2 else 286
        pen.rounded_rectangle((x,y+30,x+width,y+81),8,'#fafbf8','#c2d0c8',2)
        val=str(data.get(key,''))
        limit=40 if i<2 else 18
        label(x+12,y+41,val if len(val)<=limit else val[:limit-1]+'…',20)
    label(796,264,'PREDICTED AVERAGE',18,'#efbf72','Sans-Bold')
    label(796,323,'—' if score is None else f'{score:.2f}',84,'white','Serif')
    label(796,436,'out of 5 stars',25,'#d0dfd9')
    pen.rounded_rectangle((796,505,1180,517),6,'#41685f')
    if score is not None:
        pen.rounded_rectangle((796,505,796+384*score/5,517),6,'#efbf72')
    label(796,568,'Enter details and select' if score is None else 'Linear SVR estimate',21,'white')
    label(796,599,'Predict rating' if score is None else 'Test MAE   /   0.18 stars',20,'#d0dfd9')
    buf=BytesIO()
    im.save(buf,'PNG')
    return buf.getvalue()
