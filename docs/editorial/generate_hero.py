"""Original conceptual data-audit animation. Requires Pillow and local fonts; no app capture."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import os, math
OUT=Path(__file__).resolve().parent
W,H=1200,420
BG='#100E17'; INK='#F4F0FA'; BLUE='#B794F6'; MUTED='#A89BB8'; LINE='#3B304B'; TEAL='#7BC4A6'; AMBER='#D6BE91'; WHITE='#211B30'

def font(size,bold=False,mono=False):
    candidates=([os.environ.get('EDA_MONO_FONT'), '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf','C:/Windows/Fonts/consola.ttf'] if mono else [os.environ.get('EDA_BOLD_FONT' if bold else 'EDA_FONT'),'/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','C:/Windows/Fonts/segoeuib.ttf' if bold else 'C:/Windows/Fonts/segoeui.ttf'])
    for p in candidates:
        if p and Path(p).is_file(): return ImageFont.truetype(p,size)
    raise RuntimeError('Set EDA_FONT, EDA_BOLD_FONT and EDA_MONO_FONT to local font files.')

def frame(stage,p):
    im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    def txt(x,y,s,size=16,fill=INK,bold=False,mono=False): d.text((x,y),s,font=font(size,bold,mono),fill=fill)
    def rr(box,fill,outline=None,r=12): d.rounded_rectangle(box,r,fill=fill,outline=outline,width=1)
    # restrained page grid and project identity
    for x in range(0,W,40): d.line((x,0,x,H),fill='#191523')
    for y in range(0,H,40): d.line((0,y,W,y),fill='#191523')
    d.rectangle((0,0,9,H),fill=BLUE)
    txt(40,30,'ZEROAPI  /  DATA OBSERVATORY',14,BLUE,True,True)
    txt(38,81,'ZeroAPI',54,INK,True); txt(38,143,'AutoEDA',54,BLUE,True)
    txt(42,223,'Inspect. Transform. Evaluate.',21,INK,True)
    txt(42,261,'Data audit • Reproducible workflows',16,MUTED)
    txt(42,286,'No external runtime APIs',16,MUTED)
    rr((40,340,478,380),'#302641'); txt(55,350,'STUDIO 2.0 RC1 / AMETHYST',15,BLUE,True,True)
    # analytic panel
    rr((510,24,1165,395),WHITE,LINE,18)
    labels=['01 / INSPECT','02 / TRANSFORM','03 / VERIFY RECIPE','04 / EVALUATE']
    for i,l in enumerate(labels):
        x=528+i*157; rr((x,43,x+151,73),BLUE if i==stage else '#302641',r=6); txt(x+8,51,l,11,'#100E17' if i==stage else MUTED,True,True)
    if stage<2:
        txt(535,87,'Illustrative input' if stage==0 else 'After duplicate removal',21,INK,True)
        rows=[('A','10'),('B','12'),('C','—'),('D','14'),('E','16'),('B','12')]
        if stage==1: rows=rows[:-1]
        rr((535,125,808,348),'#100E17',LINE,9)
        txt(553,135,'ROW',13,MUTED,True,True); txt(695,135,'VALUE',13,MUTED,True,True)
        for j,(key,value) in enumerate(rows):
            y=162+j*30
            if j==2: rr((545,y-2,798,y+25),'#48392A',r=4)
            elif j==5: rr((545,y-2,798,y+25),'#3B2D51',r=4)
            txt(553,y,key,15,INK,mono=True); txt(695,y,value,15,INK,mono=True)
        for y,lab,val,col in [(131,'ROWS',str(len(rows)),BLUE),(202,'MISSING','1',AMBER),(273,'DUPLICATES','1' if stage==0 else '0',TEAL if stage==1 else BLUE)]:
            rr((827,y,1142,y+61),'#100E17',LINE,8); txt(844,y+9,lab,13,MUTED,True,True);txt(1060,y+13,val,27,col,True,True)
        txt(535,363,'Toy dataset • not measured application output',13,MUTED)
    elif stage==2:
        txt(535,87,'Reproducible transformation history',21,INK,True)
        for i,(label,sub) in enumerate([('INPUT FINGERPRINT','Original dataset identity'),('DROP DUPLICATES','Explicit operation + parameters'),('OUTPUT FINGERPRINT','Compare replayed result')]):
            y=135+i*73; rr((535,y,1140,y+58),'#302641' if i<=int(p*3) else '#302641',LINE,8);txt(552,y+9,label,14,BLUE,True,True);txt(552,y+29,sub,14,MUTED)
            if i<2:d.line((839,y+59,839,y+70),fill=BLUE,width=3)
        txt(535,363,'Conceptual recipe v2 provenance • no fabricated hash',13,MUTED)
    else:
        txt(535,87,'Evaluation with a reserved holdout',21,INK,True)
        rr((535,132,1140,193),'#302641',LINE,9);txt(551,144,'DATASET',13,BLUE,True,True);txt(551,165,'Duplicate-aware partitioning',16,INK)
        d.line((839,194,839,217),fill=BLUE,width=2);d.line((684,217,995,217),fill=BLUE,width=2)
        for x,label,sub in [(535,'DEVELOPMENT','Cross-validation'),(849,'RESERVED HOLDOUT','Final consultation')]:
            d.line((x+149,217,x+149,235),fill=BLUE,width=2);rr((x,236,x+291,319),'#233D37' if x==535 else '#48392A',LINE,8);txt(x+15,251,label,13,TEAL if x==535 else AMBER,True,True);txt(x+15,279,sub,17,INK,True)
        txt(535,363,'Conceptual protocol • no performance claims',13,MUTED)
    d.line((535,386,1140,386),fill=LINE,width=2)
    d.line((535,386,535+int(605*(stage+p)/4),386),fill=BLUE,width=2)
    return im

def main():
    frames=[frame(i,p/11) for i in range(4) for p in range(12)]
    # hold each conceptual phase for 2.4 s; title remains visible throughout
    frames[0].save(OUT/'hero.gif',save_all=True,append_images=frames[1:],duration=200,loop=0,optimize=True)
    frame(0,0).save(OUT/'hero-still.png',optimize=True)
if __name__=='__main__': main()
