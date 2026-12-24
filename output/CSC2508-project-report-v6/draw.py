"""Rebuild all figure PDFs from the included numbers and schematics with Python and ReportLab."""
from pathlib import Path
import json
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
fonts=Path(reportlab.__file__).resolve().parent/'fonts'
for family,filename in [('Vera','Vera.ttf'),('Vera-Bold','VeraBd.ttf')]:
    pdfmetrics.registerFont(TTFont(family,str(fonts/filename)))
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
D=Path(__file__).resolve().parent
G=D/'figures'
G.mkdir(exist_ok=True)
data=json.loads((D/'figure-values.json').read_text())
ink='#162F43';teal='#00665F';gray='#4B6070';line='#BBCAD3';red='#AC4723';blue='#285788'
W=240
def start(name,h):
    global c
    c=Canvas(str(G/(name+'.pdf')),pagesize=(W,h),invariant=1,initialFontName='Vera')
    c.setTitle(name.replace('-',' ').title());c.setAuthor('CSC2508 project')
def text(x,y,t,size=9,color=ink,b=False,a='l'):
    c.setFont('Vera-Bold' if b else 'Vera',size)
    c.setFillColor(HexColor(color))
    {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[a](x,y,t)
def rule(x,y,x2,y2,color=line,w=.55):
    c.setLineWidth(w);c.setStrokeColor(HexColor(color));c.line(x,y,x2,y2)
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,y,w,h,stroke=0,fill=1)
def whisker(x,l,m,h,y,col):
    rule(x(l),y,x(h),y,col,1.85)
    for j in (l,h):rule(x(j),y-3,x(j),y+3,col,1.15)
    c.setFillColor(HexColor(col))
    c.circle(x(m),y,2.4,stroke=0,fill=1)
def done():c.showPage();c.save()

# A one-column view of the observed insertion. Vertical white gaps are cuts.
start('insertion',92)
text(0,83,'Encoding groups',7.7,ink,True)
text(238,83,'Writes',7.7,ink,True,'r')
rule(0,79,239,79)
for i,r in enumerate(data['example']):
    y=67-19*i
    label=['Before','Anchors','Replay'][i]
    text(0,y-2.8,label,8,ink,i==1)
    text(236,y-2.8,'-' if i==0 else str(r['writes']),8,ink,True,'r')
    ids=[str(j) for j in range(13)]
    if i:ids.insert(2,'X')
    pos=0
    def xpos(j):return 40+12.65*(j+(not i and j>=2))
    for n,g in enumerate(r['ends']):
        col=gray if not i else teal if i==1 and n else red
        bg='#E7EDF1' if not i else '#D9F0EA' if i==1 and n else '#FCE7DC'
        x=xpos(pos)
        end=xpos(pos+g-1)+11.2
        box(x,y-6.4,end-x,12.8,bg)
        for j in range(pos,pos+g):
            t=ids[j]
            xx=xpos(j)
            if t=='X':box(xx,y-6.4,11.2,12.8,blue)
            text(xx+5.6,y-2.5,t,7.2,'#FFFFFF' if t=='X' else col,t in ('X','2'),'c')
        rule(x,y-6.4,end,y-6.4,col,1.1)
        pos+=g
    assert pos==len(ids)
for x,s,co in [(1,'Inserted chunk',blue),(79,'Re-encoded group',red),(166,'Reused group',teal)]:
    box(x,3,6,6,co)
    text(x+9,3,s,7.2,ink)
done()

start('quality',103)
x=lambda v:57+(v+.04)/.08*102
text(0,94,'Cap / overlap',7.1,ink,True)
text(239,94,'Gap and 95% CI',7.2,ink,True,'r')
text(x(-.02)-2.3,94,'Margin',7.2,red,True,'c')
text(x(0)+1.6,94,'Zero',7.2,gray,True,'c')
rule(0,90,240,90,line)
for tick in [-.04,-.02,0,.02,.04]:
    if tick==-.02:c.setDash(2,1.8)
    rule(x(tick),14,x(tick),89,red if tick==-.02 else gray if tick==0 else '#D6E0E7',.85 if tick in (-.02,0) else .45)
    c.setDash()
    text(x(tick),4,'0' if not tick else f'{tick:+.2f}',6.9,gray,False,'c')
for i,r in enumerate(data['quality']):
    y=77-25*i
    co=teal if i==0 else blue
    lo,m,hi=[float(r[k]) for k in ('lower_95','delta_a_minus_b','upper_95')]
    text(0,y-2.6,['4,096 / 512','2,048 / 256','1,024 / 128'][i],7.5,co,i==0)
    whisker(x,lo,m,hi,y,co)
    text(239,y+1.4,f'{m:+.5f}',7.9,co,True,'r')
    text(239,y-7.4,f'[{lo:+.5f}, {hi:+.5f}]',7.1,co,False,'r')
done()

start('work',118)
x=lambda v:56+(v+700)/950*108
text(0,109,'Edit',7.4,ink,True)
text(56,109,'Fewer tokens',7.3,teal,True)
text(158,109,'More',7.3,red,True,'r')
text(239,109,'Gap and 95% CI',7.2,ink,True,'r')
rule(0,104,240,104,line)
for tick in [-600,-400,-200,0,200]:
    rule(x(tick),14,x(tick),104,gray if tick==0 else '#D6E0E7',.85 if tick==0 else .5)
    text(x(tick),4,str(tick),7,gray,False,'c')
rule(0,38,240,38,line)
for i,r in enumerate(data['edits']):
    y=[93,71,49,26][i]
    lo,m,hi=[float(r[k]) for k in ('lower95','delta','upper95')]
    col=teal if m<0 else red
    text(0,y-2.7,['Replacement','Insertion','Removal','All edits'][i],7.4,ink,i==3)
    whisker(x,lo,m,hi,y,col)
    text(239,y+1.2,f'{m:+.1f}',8,col,True,'r')
    text(239,y-7.3,f'[{lo:+.1f}, {hi:+.1f}]',7.2,col,False,'r')
done()

# Two examples, stacked so that each label is readable at one column.
start('two-stages',116)
green_bg='#D9F0EA'
light='#EAF0F4'
pale='#EBF2F9'
text(0,107,'Index time',8,ink,True)
text(238,107,'C borrows context from B and D',7.5,teal,True,'r')
rule(0,103,239,103)
def tile(l,b,w,s,fill,fg=ink):
    box(l,b,w,14,fill)
    text(l+w/2,b+4.2,s,8,fg,True,'c')
for j,k in enumerate(('A','B','C','D','E')):
    x=65+35*j
    tile(x,84,32,k,green_bg if j==2 else light,teal if j==2 else ink)
    if 1<=j<=3:
        tile(x,66,32,k,teal if j==2 else pale,'#FFFFFF' if j==2 else blue)
for x in (133.5,168.5):rule(x,82,x,99,ink,1)
text(0,88,'Groups',7.8,gray)
text(0,70,'Input for C',7.8,gray)
text(0,49,'Query time',8,ink,True)
text(238,49,'Only the two X passages trade places',7.5,teal,True,'r')
rule(0,44,239,44)
for j,(a,b) in enumerate(zip(['X.3','Y.2','X.7'],['X.7','Y.2','X.3'])):
    x=65+58.5*j
    for y,l in [(25,a),(7,b)]:
        tile(x,y,55,l,light if j==1 else green_bg,gray if j==1 else teal)
text(0,29,'Before',7.8,gray)
text(0,11,'After',7.8,gray)
done()

W=475
# Intervals share a linear scale. The zero line is distinct from the plot guides.
start('paired-gains',138)
pairs=json.loads((D/'tables'/'intervals.json').read_text())
text(0,126,'Contrast',9.4,ink,True)
text(111,126,'MLDR Test',9.4,ink,True)
text(298,126,'COVID-QA',9.4,ink,True)
for j,field in enumerate(['mldr-heldout','covid-qa']):
    left=111+j*187
    x=lambda v:left+(v+.04)*125/.08
    for t in [-.04,-.02,0,.02,.04]:
        rule(x(t),16,x(t),118,gray if t==0 else '#D1DEE5',.86 if t==0 else .45)
        text(x(t),4,'0' if t==0 else f'{t:+.2f}',8,gray,False,'c')
    text(left+174,126,'Change',8.6,gray,True,'r')
    for i,(pair,y) in enumerate(zip(pairs,[107,89,63,45,27])):
        lo,mu,hi=pair[field]
        assert -.04<=lo<=mu<=hi<=.04
        col=teal if i==0 else (blue if i==1 else (ink if i==3 else gray))
        whisker(x,lo,mu,hi,y,col)
        text(left+174,y-3,f'{mu:+.5f}',9.2,col,i in (0,3),'r')
        if not j:text(0,y-3,pair['contrast'],9.1,col,i in (0,3))
rule(0,119,475,119,line)
rule(0,77,475,77,line)
done()
