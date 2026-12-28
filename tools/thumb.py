"""金口袋 固定風格縮圖。用法: python3 thumb.py config.json out.png
config: kind ta|news, mood bear|bull|range, coin BTC|ETH, price "$48,317", date "12/28",
 line1 白字(<=7字), line2 大字(<=6字), tag 短標(<=9字),
 candles [[open,high,low,close],...] 18根以上, path [預測價位,...](2~4點), level 關鍵價(可省略), level_text,
 chips [三個短詞](news 用)"""
import sys,json,math
from PIL import Image,ImageDraw,ImageFont,ImageFilter
S=2; W,H=1280*S,720*S
CJK='/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc'
MOOD={'bear':((255,59,72),(92,8,26)),'bull':((24,230,132),(4,78,52)),'range':((255,170,30),(96,52,4)),'news':((64,156,255),(8,44,110))}
GOLD=(255,214,10); WHITE=(255,255,255); INK=(6,9,18); UP=(24,214,124); DN=(255,64,78)
font=lambda s:ImageFont.truetype(CJK,int(s*S),index=3)
p2=lambda *v:tuple(int(x*S) for x in v)
def fit(t,maxw,size,lo=60):
    while size>lo and font(size).getlength(t)>maxw*S: size-=2
    return size
def text(im,xy,t,size,fill,stroke=0,anchor='ls',shadow=0):
    d=ImageDraw.Draw(im); f=font(size); x,y=p2(*xy)
    if shadow: d.text((x+shadow*S,y+shadow*S),t,font=f,fill=(0,0,0),stroke_width=int(stroke*S),stroke_fill=(0,0,0),anchor=anchor)
    d.text((x,y),t,font=f,fill=fill,stroke_width=int(stroke*S),stroke_fill=INK,anchor=anchor)
def glow(im,draw,r,k=1):
    q=Image.new('RGBA',(W//4,H//4),(0,0,0,0)); L=Image.new('RGBA',(W,H),(0,0,0,0)); draw(ImageDraw.Draw(L))
    q=L.resize(q.size,Image.BILINEAR).filter(ImageFilter.GaussianBlur(r*S/4))
    for _ in range(k): im.alpha_composite(q.resize((W,H),Image.BICUBIC))
    im.alpha_composite(L)
def main(c,out):
    news=c['kind']=='news'; hot,deep=MOOD['news' if news else c['mood']]
    im=Image.new('RGBA',(W,H),INK+(255,)); g=Image.new('RGBA',(320,180),(0,0,0,0)); d=ImageDraw.Draw(g)
    d.ellipse((120,-20,380,210),fill=deep+(255,)); d.ellipse((190,30,330,160),fill=tuple(int(a*.45) for a in hot)+(200,))
    im.alpha_composite(g.filter(ImageFilter.GaussianBlur(30)).resize((W,H),Image.BICUBIC))
    rays=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(rays); cx,cy=p2(960,330)
    for a in range(0,360,15):
        q=[(cx+3000*math.cos(math.radians(a+b)),cy+3000*math.sin(math.radians(a+b))) for b in(0,6)]; d.polygon([(cx,cy)]+q,fill=(255,255,255,11))
    im.alpha_composite(rays); d=ImageDraw.Draw(im)
    if not news:
        K=c['candles'][-18:]; P=[k[3] for k in K[-1:]]+c['path']; lo=min([k[2] for k in K]+P); hi=max([k[1] for k in K]+P)
        x0,x1,y0,y1=735,1035,150,585; X=lambda i:x0+(x1-x0)*(i+.5)/len(K); Y=lambda v:y1-(v-lo)/(hi-lo)*(y1-y0); bw=(x1-x0)/len(K)*.36
        def cand(d):
            for i,(o,h,l,cl) in enumerate(K):
                col=(UP if cl>=o else DN)+(255,); d.line(p2(X(i),Y(h),X(i),Y(l)),fill=col,width=int(3*S)); a,b=sorted((Y(o),Y(cl))); d.rounded_rectangle(p2(X(i)-bw,a,X(i)+bw,max(b,a+4)),radius=2*S,fill=col)
        glow(im,cand,7); d=ImageDraw.Draw(im)
        if c.get('level'):
            y=Y(c['level'])
            for x in range(735,1250,26): d.line(p2(x,y,x+14,y),fill=WHITE+(255,),width=int(3*S))
            f=font(34); t=c.get('level_text',''); w=f.getlength(t)/S+36
            if t: d.rounded_rectangle(p2(1240-w,46,1240,102),radius=12*S,fill=WHITE); d.text(p2(1240-w/2,73),t,font=f,fill=INK,anchor='mm')
        n=len(P)-1; pts=[(X(len(K)-1)+10+(1205-X(len(K)-1)-10)*i/n,Y(v)) for i,v in enumerate(P)]
        def arrow(d,w,col):
            xy=[p2(*q) for q in pts]; (ax,ay),(bx,by)=xy[-2:]; a=math.atan2(by-ay,bx-ax); L=62*S; bk=(bx-L*.6*math.cos(a),by-L*.6*math.sin(a))
            d.line(xy[:-1]+[bk],fill=col,width=int(w*S),joint='curve')
            for q in xy[:-1]: d.ellipse((q[0]-w*S/2,q[1]-w*S/2,q[0]+w*S/2,q[1]+w*S/2),fill=col)
            e=(w-22)*S/2; r=L*.85+e*1.6; tip=(bx+(e*1.8)*math.cos(a),by+(e*1.8)*math.sin(a))
            d.polygon([tip]+[(tip[0]-(r+e)*math.cos(a+s*.52),tip[1]-(r+e)*math.sin(a+s*.52)) for s in(-1,1)],fill=col)
        glow(im,lambda d:arrow(d,22,hot+(255,)),16,2); arrow(ImageDraw.Draw(im),34,WHITE+(255,)); arrow(ImageDraw.Draw(im),22,hot+(255,))
    else:
        cols=[GOLD,WHITE,hot]
        for i,t in enumerate(c['chips'][:3]):
            y=150+i*150; L=Image.new('RGBA',(W,H),(0,0,0,0)); q=ImageDraw.Draw(L); q.rounded_rectangle(p2(800,y,1230,y+120),radius=20*S,fill=INK+(235,),outline=cols[i]+(255,),width=5*S)
            q.ellipse(p2(822,y+20,902,y+100),fill=cols[i]+(255,)); q.text(p2(862,y+59),str(i+1),font=font(54),fill=INK,anchor='mm')
            q.text(p2(1070,y+59),t,font=font(fit(t,290,58,30)),fill=WHITE,anchor='mm'); im.alpha_composite(L)
    # 左側暗化，確保文字清楚
    m=Image.new('L',(64,1)); m.putdata([int(225*max(0,1-(x/64)/.62)**.7) for x in range(64)]); sh=Image.new('RGBA',(W,H),INK+(255,)); sh.putalpha(m.resize((W,H),Image.BILINEAR)); im.alpha_composite(sh)
    # 品牌列：金色口袋 + 名稱 + 日期（固定位置）
    d=ImageDraw.Draw(im); x,y=44,34
    d.rounded_rectangle(p2(x,y,x+66,y+72),radius=22*S,fill=GOLD); d.rectangle(p2(x,y,x+66,y+28),fill=GOLD); d.rectangle(p2(x,y+15,x+66,y+20),fill=INK)
    d.arc(p2(x+8,y+4,x+58,y+64),20,160,fill=INK,width=3*S); text(im,(x+33,y+44),'$',30,INK,0,'mm')
    text(im,(126,y+37),'金口袋',46,WHITE,3,'lm'); f=font(28); t=c['date']+('｜一週大事' if news else '｜每日解盤'); w=f.getlength(t)/S+30
    d=ImageDraw.Draw(im); d.rounded_rectangle(p2(284,y+14,284+w,y+60),radius=10*S,fill=(38,46,68)); d.text(p2(284+w/2,y+36),t,font=f,fill=WHITE,anchor='mm')
    # 主標兩行
    a=fit(c['line1'],650,122); b=fit(c['line2'],690,176); text(im,(44,322),c['line1'],a,WHITE,9,shadow=6); text(im,(40,322+b*1.12),c['line2'],b,GOLD,12,shadow=9)
    # 底部：幣價 + 短標
    d=ImageDraw.Draw(im); y=594; x=44
    if not news:
        f=font(52); t=c['coin']+'  '+c['price']; w=f.getlength(t)/S+48; d.rounded_rectangle(p2(x,y,x+w,y+86),radius=16*S,fill=WHITE); d.text(p2(x+w/2,y+42),t,font=f,fill=INK,anchor='mm'); x+=w+18
    s=fit(c['tag'],1100-x-48,48,26); f=font(s); w=f.getlength(c['tag'])/S+48; d.rounded_rectangle(p2(x,y,x+w,y+86),radius=16*S,fill=hot); d.text(p2(x+w/2,y+42),c['tag'],font=f,fill=INK if not news and c['mood']!='bear' else WHITE,anchor='mm')
    d.rectangle((0,H-10*S,W,H),fill=GOLD); im.convert('RGB').resize((1280,720),Image.LANCZOS).save(out)
if __name__=='__main__': main(json.load(open(sys.argv[1],encoding='utf8')),sys.argv[2])
