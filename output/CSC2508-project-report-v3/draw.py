"""Rebuild all figure PDFs from the included numbers and schematics with Python and ReportLab."""
import json
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
D=Path(__file__).resolve().parent
G=D/'figures'
G.mkdir(exist_ok=True)
data=json.loads((D/'figure-values.json').read_text())
ink='#162F43';teal='#00665F';gray='#4B6070';line='#BBCAD3';red='#AC4723';blue='#285788'
W=475
def start(name,h):
    global c
    c=Canvas(str(G/(name+'.pdf')),pagesize=(W,h),invariant=1)
    c.setTitle(name.replace('-',' ').title());c.setAuthor('CSC2508 project')
def text(x,y,t,size=9,color=ink,b=False,a='l'):
    c.setFont('Helvetica-Bold' if b else 'Helvetica',size)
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
    c.circle(x(m),y,3.1,stroke=0,fill=1)
def done():c.showPage();c.save()
start('insertion',116)
text(1,105,'Grouping',9,gray,True)
text(98,105,'Chunk ID suffix in document order',9,gray,True)
text(472,105,'Writes',9,gray,True,'r')
rule(0,99,W,99)
for i,r in enumerate(data['example']):
    y=79-26*i
    text(1,y-3,['Before edit','Content anchor','Position replay'][i],9.8,ink,i==1)
    text(465,y-3,'-' if i==0 else str(r['writes']),10,ink,True,'r')
    ids=[str(j) for j in range(13)]
    if i:ids.insert(2,'X')
    pos=0
    def xpos(j):return 98+23.35*(j+(not i and j>=2))
    for n,g in enumerate(r['ends']):
        col=gray if not i else teal if i==1 and n else red
        bg='#E7EDF1' if not i else '#D9F0EA' if i==1 and n else '#FCE7DC'
        x=xpos(pos);end=xpos(pos+g-1)+21.7
        box(x,y-8.5,end-x,17,bg)
        for j in range(pos,pos+g):
            t=ids[j];xx=xpos(j)
            if t=='X':box(xx,y-8.5,21.7,17,blue)
            text(xx+10.85,y-3,t,9.3,'#FFFFFF' if t=='X' else col,t in ('X','2'),'c')
        rule(x,y-8.4,end,y-8.4,col,1.4)
        if n<len(r['ends'])-1:rule(end+.82,y-9,end+.82,y+9,'#FFFFFF',3.25)
        pos+=g
    assert pos==len(ids)
for x,s,co in [(98,'New chunk X',blue),(197,'Re-encoded group',red),(325,'Reused group',teal)]:
    box(x,2,8,8,co);text(x+12,2,s,8.8,ink)
done()
start('quality',120)
x=lambda v:99+(v+.04)/.08*209
text(1,106,'Cap / overlap',9.1,gray,True)
text(321,106,'Difference and 95% interval',9.1,gray,True)
text(x(-.02),106,'Margin',8.5,red,True,'c')
text(x(0),106,'Zero',8.5,gray,True,'c')
for tick in [-.04,-.02,0,.02,.04]:
    if tick==-.02:c.setDash(3,2)
    rule(x(tick),19,x(tick),100,red if tick==-.02 else gray if tick==0 else '#D6E0E7',1 if tick in (-.02,0) else .45)
    c.setDash()
    text(x(tick),5,'0' if not tick else f'{tick:+.2f}',8.4,gray,False,'c')
for i,r in enumerate(data['quality']):
    y=85-25*i
    co=teal if i==0 else blue
    lo,m,hi=[float(r[k]) for k in ('lower_95','delta_a_minus_b','upper_95')]
    text(1,y-3,['4,096 / 512','2,048 / 256','1,024 / 128'][i],9.7,co,i==0)
    whisker(x,lo,m,hi,y,co)
    text(321,y-3,f'{m:+.5f}   [{lo:+.5f}, {hi:+.5f}]',9.5,co,i==0)
done()
start('work',128)
x=lambda v:88+(v+700)/950*160
text(1,116,'Operation',9,gray,True)
text(88,116,'Fewer tokens',8.8,teal,True)
text(249,116,'More',8.8,red,True,'r')
text(296,116,'Anchor',9,gray,True,'r')
text(344,116,'Replay',9,gray,True,'r')
text(473,116,'Difference and 95% CI',9,gray,True,'r')
for tick in [-600,-400,-200,0,200]:
    rule(x(tick),18,x(tick),108,gray if tick==0 else '#D6E0E7',.85 if tick==0 else .5)
    text(x(tick),5,str(tick),8.5,gray,False,'c')
rule(0,40,474,40,line)
for i,r in enumerate(data['edits']):
    y=[97,75,53,27][i]
    lo,m,hi=[float(r[k]) for k in ('lower95','delta','upper95')]
    col=teal if m<0 else red
    text(1,y-3,['Replacement','Insertion','Removal','All edits'][i],9.4,ink,i==3)
    whisker(x,lo,m,hi,y,col)
    for j,k in enumerate(['anchored','control']):text([296,344][j],y-3,f"{float(r[k]):,.1f}",9.3,ink,i==3,'r')
    text(473,y-3,f'{m:+.1f}  [{lo:+.1f}, {hi:+.1f}]',9.1,col,i==3,'r')
done()

# Draft 3. A schematic with two independent examples.
start('two-stages',90)
green_bg='#D9F0EA'
light='#EAF0F4'
pale='#EBF2F9'
text(0,79,'INDEX  /  Repair one group',9.5,ink,True)
text(245,79,'QUERY  /  Keep each source in place',9.5,ink,True)
rule(0,73,223,73);rule(245,73,475,73)
def tile(l,b,w,s,fill,fg=ink):
    box(l,b,w,15,fill)
    text(l+w/2,b+4.2,s,9.1,fg,True,'c')
for j,k in enumerate(('A','B','C','D','E')):
    x=67+31*j
    tile(x,51,28,k,green_bg if j==2 else light,teal if j==2 else ink)
    if 1<=j<=3:
        tile(x,29,28,k,teal if j==2 else pale,'#FFFFFF' if j==2 else blue)
for x in (127.5,158.5):rule(x,49,x,68,ink,1.05)
text(0,55,'Groups',9,gray);text(0,33,'Input for C',9,gray)
text(0,8,'Only C borrows context from B and D.',9,teal,True)
for j,(a,b) in enumerate(zip(['X.3','Y.2','X.7'],['X.7','Y.2','X.3'])):
    x=312+54*j
    for y,l in [(51,a),(29,b)]:
        tile(x,y,48,l,light if j==1 else green_bg,gray if j==1 else teal)
text(245,55,'Before',9,gray);text(245,33,'After',9,gray)
text(245,8,'X.7 moves from third to first. Y.2 stays put.',9,teal,True)
done()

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
