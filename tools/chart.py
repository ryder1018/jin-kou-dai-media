"""金口袋 看盤影片引擎。用法: python3 chart.py story.json cues.json narration.wav out.mp4   (加 --still 3.2,10 out_dir 只輸出畫面)
story: {"symbol":"BTC / USDT","date":"12/29","source":"CoinMarketCap","data":{"4h":[[iso時間,開,高,低,收,量],...]},"series":{"4h":{"cvd_spot":[...]}},"lines":[...]}
兩個幣: data 的鍵寫成 "BTC:4h" "ETH:4h"，lines 的 tf 用同樣寫法，並加 "coins":{"BTC":{"symbol":"BTC / USD","price":..,"chg24":..},"ETH":{...}}
lines[k] 對應 cues[k]，欄位:
 sub 字幕(用 | 斷句，*字* 為黃色重點)   tf 週期(切換即換圖並清空畫線)   view {"from":-60,"to":10} 以最後一根為 0 的可視範圍   reveal true 開場K線逐根長出
 pane null|"macd"|"rsi"|"vol"(只限日線)|series 名稱   do [動作,...] 每個動作可加 "c":第幾個斷句開始(0起) 或 "at":0~1，"dur":秒
動作 t: hline{price,label,color,from} zone{lo,hi,from,to,label,color} trend{a:[i,價],b:[i,價],label,color} path{pts:[[i,價],...],label,color}
 circle{at_pt:[i,價],r,color} tag{at_pt,text,color,up} heat{price,power 0~1,label,color} badge{text,color} cursor{to:[i,價]} ma{n,color} clear{}
i 可為相對索引(0=最後一根, -5=往前5根, 正數=未來) 或 ISO 時間字串。color: up dn gold blue white purple"""
import sys,json,math,subprocess
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
W,H,FPS=1920,1080,30; XR=1784; TOP=70; BOT=905; AX=944
C={'up':(38,208,132),'dn':(246,70,93),'gold':(255,206,40),'blue':(76,154,255),'white':(240,244,250),'purple':(186,120,255),'mute':(128,138,158)}
BG=(13,16,24); GRID=(27,32,44); cv2.setNumThreads(2)
BK='/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc'; BD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
_f={}; _s={}
def font(s,b=0):
    k=(s,b)
    if k not in _f: _f[k]=ImageFont.truetype(BK if b else BD,s,index=3)
    return _f[k]
def sprite(t,s,col,b=0,stroke=0,bg=None,pad=(0,0),rad=8):
    k=(t,s,col,b,stroke,bg,pad)
    if k in _s: return _s[k]
    f=font(s,b); runs=[]; hot=False
    for p in t.split('*'): 
        if p: runs.append((p,C['gold'] if hot else col))
        hot=not hot
    w=int(sum(f.getlength(p) for p,_ in runs))+2*stroke+2*pad[0]+2; h=int(s*1.32)+2*stroke+2*pad[1]
    im=Image.new('RGBA',(w,h),(0,0,0,0)); d=ImageDraw.Draw(im)
    if bg: d.rounded_rectangle((0,0,w-1,h-1),radius=rad,fill=bg+(235,) if len(bg)==3 else bg)
    x=pad[0]+stroke
    for p,c in runs: d.text((x,h/2),p,font=f,fill=c,anchor='lm',stroke_width=stroke,stroke_fill=(0,0,0)); x+=f.getlength(p)
    a=np.asarray(im).astype(np.float32); _s[k]=(a[...,:3],a[...,3:]/255); return _s[k]
def blit(F,sp,x,y,al=1.,ax=0,ay=0):
    c,a=sp; h,w=c.shape[:2]; x=int(round(x-w*ax)); y=int(round(y-h*ay)); x0,y0,x1,y1=max(x,0),max(y,0),min(x+w,W),min(y+h,H)
    if x1<=x0 or y1<=y0 or al<=0: return
    A=a[y0-y:y1-y,x0-x:x1-x]*al; R=F[y0:y1,x0:x1]; R[:]=(R*(1-A)+c[y0-y:y1-y,x0-x:x1-x]*A).astype(np.uint8)
def shade(F,x0,y0,x1,y1,col,al):
    x0,y0,x1,y1=[int(v) for v in (max(x0,0),max(y0,0),min(x1,XR),min(y1,H))]
    if x1>x0 and y1>y0 and al>0: R=F[y0:y1,x0:x1]; R[:]=cv2.addWeighted(R,1-al,np.full_like(R,col),al,0)
def P(x,y): return (int(np.clip(x,-9e3,9e3)*16),int(np.clip(y,-9e3,9e3)*16))
def seg(F,a,b,col,w=2): cv2.line(F,P(*a),P(*b),col,w,cv2.LINE_AA,4)
def dash(F,a,b,col,w=1,on=9,off=8):
    L=math.hypot(b[0]-a[0],b[1]-a[1]); u=0
    while u<L: v=min(u+on,L); seg(F,(a[0]+(b[0]-a[0])*u/L,a[1]+(b[1]-a[1])*u/L),(a[0]+(b[0]-a[0])*v/L,a[1]+(b[1]-a[1])*v/L),col,w); u+=on+off
E_=lambda u:(lambda u:u*u*u*(u*(6*u-15)+10))(min(max(u,0),1))
def fmt(v): return f'{v:,.0f}' if v>=1000 else f'{v:,.2f}'
def ema(a,n):
    k=2/(n+1); o=[a[0]]
    for v in a[1:]: o.append(o[-1]+k*(v-o[-1]))
    return np.array(o)
class TF:
    def __init__(s,name,rows,ser):
        s.key=name; s.coin,s.name=name.split(':') if ':' in name else ('',name); s.t=[r[0] for r in rows]; A=np.array([[float(x) for x in r[1:6]] for r in rows]); s.o,s.h,s.l,s.c,s.v=A.T; s.n=len(A); s.ser=dict(ser or {})
        m=ema(s.c,12)-ema(s.c,26); g=ema(m,9); s.macd=(m,g,m-g); d=np.diff(s.c,prepend=s.c[0]); u=ema(np.maximum(d,0),27); w=ema(np.maximum(-d,0),27); s.rsi=100-100/(1+u/np.maximum(w,1e-9))
        s.ix={t[:16]:i for i,t in enumerate(s.t)}
    def i(s,v):
        if isinstance(v,str):
            if v[:16] not in s.ix: raise SystemExit(f'{s.name} 沒有時間 {v}')
            return s.ix[v[:16]]
        return s.n-1+v
    def ma(s,n): c=np.cumsum(np.insert(s.c,0,0)); o=np.full(s.n,np.nan); o[n-1:]=(c[n:]-c[:-n])/n; return o
def build(story,cues):
    tfs={k:TF(k,v,story.get('series',{}).get(k)) for k,v in story['data'].items()}; segs=[]; subs=[]; cur=[]; end=cues[-1]['end']+.9; pos=None
    assert len(story['lines'])==len(cues),'lines 與 cues 數量不同'
    for k,(L,q) in enumerate(zip(story['lines'],cues)):
        s,e=q['start'],q['end']; parts=L['sub'].split('|'); import re
        sp=[x for x in re.split('[，。？！、；]',q['text']) if x]; wt=[len(x) for x in (sp if len(sp)==len(parts) else [p.replace('*','') for p in parts])]; cum=np.concatenate([[0],np.cumsum(wt)])/sum(wt); T=[s+(e-s)*u for u in cum]
        nx=cues[k+1]['start'] if k+1<len(cues) else end-.3
        for j,p in enumerate(parts): subs.append((T[j],T[j+1] if j+1<len(parts) else nx,p))
        if L.get('tf') and (not segs or segs[-1]['tf'].key!=L['tf']): segs.append(dict(tf=tfs[L['tf']],t0=0 if not segs else s-.08,views=[],obj=[],pane=[(-9,None)],cur=[],reveal=None))
        g=segs[-1]; tf=g['tf']
        if L.get('reveal'): g['reveal']=(s,e)
        if 'pane' in L: 
            if L['pane']=='vol' and tf.name!='1d' and not story.get('vol_ok'): raise SystemExit('vol 只能用在 1d：此資料源的盤中成交量是滾動 24 小時值')
            g['pane'].append((s,L['pane']))
        n=0
        for a in L.get('do',[]):
            a=dict(a); t0=T[min(a['c'],len(parts)-1)]+.05 if 'c' in a else s+(e-s)*a.get('at',min(.05+.22*n,.8)); n+=1; a['t0']=t0; a['d']=a.get('dur',{'path':1.5,'circle':.55,'trend':.7,'cursor':.45}.get(a['t'],.45)); a['t1']=1e9
            a['color']=a.get('color','gold')
            if a['t']=='clear':
                for o in g['obj']: o['t1']=min(o['t1'],t0)
                continue
            for f in('a','b','at_pt','to') :
                if f in a and isinstance(a[f],list): a[f]=(tf.i(a[f][0]),float(a[f][1]))
            if a['t']=='path': a['pts']=[(tf.i(p[0]),float(p[1])) for p in a['pts']]
            if a['t'] in('hline','zone'): a['x0']=tf.i(a.get('from',-(tf.n-1)))
            if a['t']=='zone': a['x1']=tf.i(a['to']) if 'to' in a and not isinstance(a['to'],tuple) else tf.n+400
            g['obj'].append(a); K=g['cur']; st=None
            if a['t'] in('trend',): st,en=a['a'],a['b']
            elif a['t']=='path': st,en=a['pts'][0],a['pts'][-1]
            elif a['t'] in('circle','tag'): st=en=a['at_pt']
            elif a['t']=='cursor': st=en=a['to']
            elif a['t'] in('hline','heat'): st=en=(tf.n-1+3,a['price'])
            if st: K+= [(t0-.02 if a['t']!='cursor' else t0+a['d'],st),(t0+a['d'],en)]; a['cur']=True
        v=L.get('view') or (None if g['views'] else {'from':-80,'to':10})
        if v or L.get('do'):
            v=v or g['views'][-1][2]; i0,i1=tf.n-1+v['from'],tf.n-1+v['to']; a0,a1=max(0,int(i0)),min(tf.n,int(i1)+1); lo,hi=tf.l[a0:a1].min(),tf.h[a0:a1].max()
            for o in g['obj']:
                if o['t1']<s: continue
                for p in ([o['price']] if 'price' in o else [])+([o['lo'],o['hi']] if o['t']=='zone' else [])+[q[1] for q in o.get('pts',[])]: lo,hi=min(lo,p),max(hi,p)
            m=(hi-lo)*.12; U=[o for o in g['obj'] if o['t']=='tag' and o['t1']>=s]; g['views'].append((s-.1,(i0,i1,lo-m*(2.6 if any(not o.get('up',True) for o in U) else 1),hi+m*(3 if any(o.get('up',True) and a0<=o['at_pt'][0]<=i1 for o in U) else 1)),v))
    return segs,subs,end
def cursor(K,t):
    if not K: return None
    if t<=K[0][0]: 
        u=E_((t-K[0][0]+.45)/.45); return (K[0][1][0]+(1-u)*6,K[0][1][1]) if t>K[0][0]-.45 else None
    for (a,p),(b,q) in zip(K,K[1:]):
        if a<=t<b:
            d=min(b-a,.42) if p!=q and b-a>1.7 else b-a; u=E_((t-(b-d))/max(d,1e-3)); return (p[0]+(q[0]-p[0])*u,p[1]+(q[1]-p[1])*u)
    return K[-1][1]
def frame(story,segs,subs,end,t):
    g=[x for x in segs if x['t0']<=t+1e-6][-1]; tf=g['tf']; story={**story,**story.get('coins',{}).get(tf.coin,{})}; F=np.empty((H,W,3),np.uint8); F[:]=BG
    V=g['views']; val=np.array(V[0][1],float); k0=V[0][0]
    for ts,tg,_ in V[1:]:
        if t>=ts: val=val+(np.array(tg)-val)*E_((t-ts)/.85); k0=ts
    i0,i1,p0,p1=val; z=.012*min(t-g['t0'],12)/2; i0+=(i1-i0)*z; en=E_((t-g['t0'])/.5) if g is not segs[0] else 1; i0-=(1-en)*(i1-i0)*.25
    # 副圖
    ph=0; pn=None
    for a,b in zip(g['pane'],g['pane'][1:]+[(1e9,None)]):
        if a[0]<=t<b[0]:
            prev=g['pane'][max(g['pane'].index(a)-1,0)][1]; pn=a[1]; u=E_((t-a[0])/.45); ph=(u if pn and not prev else 1 if pn else (1-u) if prev else 0); pn=pn or prev
    yb=BOT-ph*225; bw=XR/(i1-i0); X=lambda i:(i-i0)*bw; Y=lambda p:yb-(p-p0)/(p1-p0)*(yb-TOP)
    st=(p1-p0)/6; m=10**math.floor(math.log10(st)); st=min((x*m for x in(1,2,2.5,5,10) if x*m>=st),default=st); q=math.ceil(p0/st)*st; ticks=[]
    while q<p1: y=Y(q); F[int(y):int(y)+1,:XR]=GRID; ticks.append((q,y)); q+=st
    sx=max(1,int(math.ceil((i1-i0)/9))); T=[]
    for i in range(int(i0)//sx*sx,int(i1)+1,sx):
        if 0<=i<tf.n: x=X(i+.5); F[TOP:BOT,int(min(max(x,0),XR-1))]=GRID; T.append((x,tf.t[i]))
    blit(F,sprite(f"{story['symbol'].split()[0]}  {tf.name.upper()}",150,(24,29,41),1),XR/2,(TOP+yb)/2,1,.5,.5)
    act=[(o,min((t-o['t0'])/o['d'],1),max(0,1-(t-o['t1'])/.3) if t>o['t1'] else 1) for o in g['obj'] if t>=o['t0'] and t<o['t1']+.3]
    for o,u,al in act:   # 底層：區塊與清算熱區
        c=C[o['color']]; w=E_(u)
        if o['t']=='zone': x0=X(o['x0']); x1=min(X(o['x1']+1),XR); shade(F,x0,Y(o['hi']),x0+(x1-x0)*w,Y(o['lo']),c,.17*al)
        if o['t']=='heat':
            y=Y(o['price']); hh=10+26*o.get('power',.6)
            for r,k in((1,.10),(.62,.14),(.28,.3)): shade(F,XR-(XR*.62)*w,y-hh*r,XR,y+hh*r,c,k*al*(.55+.45*o.get('power',.6))*(1+.18*math.sin(t*4)))
    vis=tf.n
    if g['reveal'] and t<g['reveal'][1]: vis=int(tf.n-1-(1-E_((t-g['reveal'][0]+.1)/(g['reveal'][1]-g['reveal'][0])))*(i1-i0)*.45)+1
    a0,a1=max(0,int(i0)-1),min(vis,int(i1)+2); hw=max(1.,bw*.34)
    for i in range(a0,a1):
        x=X(i+.5); c=C['up'] if tf.c[i]>=tf.o[i] else C['dn']; seg(F,(x,Y(tf.h[i])),(x,Y(tf.l[i])),c,max(1,int(bw*.09))); y0,y1=sorted((Y(tf.o[i]),Y(tf.c[i]))); y1=max(y1,y0+1.5)
        cv2.fillConvexPoly(F,np.array([P(x-hw,y0),P(x+hw,y0),P(x+hw,y1),P(x-hw,y1)]),c,cv2.LINE_AA,4)
    for o,u,al in act:
        if o['t']=='ma':
            M=tf.ma(o['n']); b=a0+int((a1-a0)*E_(u)); pt=[P(X(i+.5),Y(M[i])) for i in range(a0,b) if M[i]==M[i]]
            if len(pt)>1: cv2.polylines(F,[np.array(pt)],False,C[o['color']],3,cv2.LINE_AA,4); blit(F,sprite(f"{o['n']} 日均線" if tf.name=='1d' else f"MA{o['n']}",26,(10,12,18),1,bg=C[o['color']],pad=(10,3)),pt[-1][0]/16-20,pt[-1][1]/16-14,al*u,1,1)
    if ph>.02:   # 副圖內容
        y0,y1=yb+8,BOT-4; F[int(yb):int(BOT)]=(16,20,29); F[int(yb):int(yb)+2]=(44,51,68); k=slice(a0,a1); nm={'macd':'MACD (12,26,9)','rsi':'RSI 14','vol':'成交量'}.get(pn,pn)
        def yy(v,lo,hi): return y1-(v-lo)/max(hi-lo,1e-9)*(y1-y0-34)
        def ln(a,lo,hi,c,w=3):
            q=[P(X(i+.5),yy(a[i],lo,hi)) for i in range(a0,min(a1,len(a)))]
            if len(q)>1: cv2.polylines(F,[np.array(q)],False,c,w,cv2.LINE_AA,4)
        if a1>a0 and y1-y0>60:
            if pn=='macd':
                m,s_,hh=tf.macd; r=max(abs(m[k]).max(),abs(s_[k]).max(),abs(hh[k]).max()); z0=yy(0,-r,r)
                for i in range(a0,a1): x=X(i+.5); v=yy(hh[i]*1.6 if abs(hh[i]*1.6)<r else math.copysign(r,hh[i]),-r,r); cv2.rectangle(F,(int(x-hw),int(min(v,z0))),(int(x+hw),int(max(v,z0))),C['up'] if hh[i]>=0 else C['dn'],-1)
                ln(m,-r,r,C['blue']); ln(s_,-r,r,C['gold'])
            elif pn=='rsi':
                for v in(30,50,70): dash(F,(0,yy(v,15,85)),(XR,yy(v,15,85)),(60,68,88)); blit(F,sprite(str(v),22,C['mute']),XR+10,yy(v,15,85),ph,0,.5)
                ln(tf.rsi,15,85,C['purple'],4); blit(F,sprite(f'{tf.rsi[a1-1]:.0f}',26,(10,12,18),1,bg=C['purple'],pad=(8,2)),XR+6,yy(tf.rsi[a1-1],15,85),ph,0,.5)
            elif pn=='vol':
                r=tf.v[k].max()
                for i in range(a0,a1): x=X(i+.5); cv2.rectangle(F,(int(x-hw),int(yy(tf.v[i],0,r))),(int(x+hw),int(y1)),C['up'] if tf.c[i]>=tf.o[i] else C['dn'],-1)
            elif pn in tf.ser:
                a=np.array(tf.ser[pn],float); w=a[k]; ln(a,w.min(),w.max(),C['blue'],4)
            blit(F,sprite(nm,24,C['mute']),18,y0,ph)
    g['tip']=None; lab=[]   # 上層畫線
    for o,u,al in act:
        c=C[o['color']]; w=E_(u); k=o['t']
        if al<1: c=tuple(int(a*al+b*(1-al)) for a,b in zip(c,BG))
        if k=='hline':
            y=Y(o['price']); x0=max(X(o['x0']),0); seg(F,(x0,y),(x0+(XR-x0)*w,y),c,4); lab.append((y,o['price'],c,al*w))
            if o.get('label'): blit(F,sprite(o['label'],32,(10,12,18),1,bg=C[o['color']],pad=(14,4)),XR-16,y-8,al*w,1,1)
        elif k=='heat':
            y=Y(o['price']); dash(F,(XR-XR*.62*w,y),(XR,y),c,2,14,10); lab.append((y,o['price'],c,al*w))
            if o.get('label'): blit(F,sprite(o['label'],32,C['white'],1,5),XR-16,y,al*w,1,.5)
        elif k=='zone' and o.get('label'): blit(F,sprite(o['label'],30,(10,12,18),1,bg=C[o['color']],pad=(12,3)),max(X(o['x0']),10)+8,Y(o['hi'])+6,al*w)
        elif k=='trend':
            (ia,pa),(ib,pb)=o['a'],o['b']; ax,ay,bx,by=X(ia+.5),Y(pa),X(ib+.5),Y(pb); sl=(by-ay)/max(bx-ax,1e-6); ex=min(XR,bx+(XR-bx)*.85); x=ax+(ex-ax)*w; seg(F,(ax,ay),(x,ay+sl*(x-ax)),c,4)
            if o.get('label') and u>.8: blit(F,sprite(o['label'],30,(10,12,18),1,bg=C[o['color']],pad=(12,3)),ex-10,ay+sl*(ex-ax)+10,al*(u-.8)*5,1,0)
        elif k=='circle':
            x,y=X(o['at_pt'][0]+.5),Y(o['at_pt'][1]); r=o.get('r',46); cv2.ellipse(F,P(x,y),(int(r*1.25*16),int(r*16)),-12,-90,-90+375*w,c,6,cv2.LINE_AA,4)
        elif k=='tag':
            x,y=X(o['at_pt'][0]+.5),Y(o['at_pt'][1]); s_=-1 if o.get('up',True) else 1; y+=s_*max([z['r']-6 if 'r' in z else 40 for z,_,_ in act if z['t']=='circle' and z['at_pt']==o['at_pt']]+[0]); blit(F,sprite(o['text'],36,(10,12,18),1,bg=C[o['color']],pad=(14,4)),x,y+s_*(24+14*(1-w)),al*w,.5,1 if s_<0 else 0); q=[P(x-9,y+s_*25),P(x+9,y+s_*25),P(x,y+s_*11)]; cv2.fillConvexPoly(F,np.array(q),c,cv2.LINE_AA,4)
        elif k=='path':
            q=[(X(i+.5),Y(p)) for i,p in o['pts']]; D=[math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(q,q[1:])]; L=sum(D)*w; pt=[q[0]]
            for a,b,d in zip(q,q[1:],D):
                if L<=0: break
                f=min(1,L/max(d,1e-6)); pt.append((a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f)); L-=d
            if u<1: g['tip']=pt[-1]
            if len(pt)>1 and w>.02:
                B=F.copy(); cv2.polylines(B,[np.array([P(*p) for p in pt])],False,c,26,cv2.LINE_AA,4); F[:]=cv2.addWeighted(F,.72,B,.28,0); cv2.polylines(F,[np.array([P(*p) for p in pt])],False,c,9,cv2.LINE_AA,4)
                (ax,ay),(bx,by)=pt[-2:]; an=math.atan2(by-ay,bx-ax); cv2.fillConvexPoly(F,np.array([P(bx+16*math.cos(an),by+16*math.sin(an))]+[P(bx-26*math.cos(an+s_*.6),by-26*math.sin(an+s_*.6)) for s_ in(-1,1)]),c,cv2.LINE_AA,4)
                blit(F,sprite(o.get('label','預測'),30,(10,12,18),1,bg=C[o['color']],pad=(12,3)),q[-1][0],q[-1][1]+(34 if q[-1][1]>q[-2][1] else -34),al*max(0,(w-.8)*5),.5,0 if q[-1][1]>q[-2][1] else 1)
    # 價格軸 / 時間軸
    F[:,XR:]=(16,20,29); F[TOP:BOT,XR:XR+1]=(44,51,68); F[BOT:]=(10,12,18); F[BOT:BOT+1,:]=(44,51,68)
    for q,y in ticks:
        if y<yb-8: blit(F,sprite(fmt(q),25,C['mute']),XR+12,y,1,0,.5)
    for x,s_ in T:
        if 60<x<XR-60: blit(F,sprite(f'{s_[5:7]}/{s_[8:10]}'+('' if tf.name in('1d','1w') else f' {s_[11:16]}'),22,C['mute']),x,BOT+4,1,.5)
    if ph>.02 and pn=='rsi':
        for v in(30,70): blit(F,sprite(str(v),22,C['mute']),XR+12,BOT-4-(v-15)/70*(225*ph-46),ph,0,.5)
    used=[]; lab.sort(key=lambda z:z[0]); ly=-99
    for y,p,c,al in lab:
        y=max(y,ly+37); ly=y; blit(F,sprite(fmt(p),27,(10,12,18),1,bg=tuple(c),pad=(9,2)),XR+4,y,al,0,.5); used.append(y)
    lc=tf.c[a1-1] if vis<tf.n and a1 else story.get('price',tf.c[-1]); y=Y(lc)
    if TOP<y<yb:
        c=C['up'] if lc>=tf.o[min(a1,tf.n)-1] else C['dn']; dash(F,(0,y),(XR,y),c,1,4,7)
        if all(abs(y-v)>36 for v in used): blit(F,sprite(fmt(lc),27,(255,255,255),1,bg=c,pad=(9,2)),XR+4,y,1,0,.5); used.append(y)
    # 十字游標
    q=cursor(g['cur'],t)
    if q:
        x,y=g['tip'] or (X(q[0]+.5),Y(q[1])); q=((i0+x/bw)-.5,p0+(yb-y)/(yb-TOP)*(p1-p0)); g2=(150,160,182)
        if TOP<y<yb and 0<x<XR:
            dash(F,(0,y),(XR,y),g2,1,7,7); dash(F,(x,TOP),(x,BOT),g2,1,7,7)
            if all(abs(y-v)>36 for v in used): blit(F,sprite(fmt(q[1]),25,(255,255,255),0,bg=(62,72,96),pad=(9,2)),XR+4,y,1,0,.5)
            i=int(round(q[0]))
            if 0<=i<tf.n: s_=tf.t[i]; blit(F,sprite(f'{s_[5:7]}/{s_[8:10]} {s_[11:16]}',22,(255,255,255),0,bg=(62,72,96),pad=(9,2)),x,BOT+3,1,.5)
            z=1.55; A=np.array([(0,0),(0,21),(5,16.5),(8.6,24),(12,22.4),(8.6,15.2),(15,14.6)])*z+(x,y); A=np.array([P(*p) for p in A]); cv2.fillPoly(F,[A],(255,255,255),cv2.LINE_AA,4); cv2.polylines(F,[A],True,(0,0,0),2,cv2.LINE_AA,4)
    # 上方列
    F[:TOP]=(16,20,29); F[TOP:TOP+1]=(44,51,68); blit(F,sprite('金口袋',38,C['gold'],1),22,TOP/2,1,0,.5); blit(F,sprite(story['symbol'],36,C['white'],1),190,TOP/2,1,0,.5)
    ch=story.get('chg24'); pr=story.get('price',tf.c[-1]); cc=C['up'] if (ch or 0)>=0 else C['dn']; blit(F,sprite(f'${fmt(pr)}'+(f'  {ch:+.2f}%' if ch is not None else ''),34,cc,1),432,TOP/2,1,0,.5)
    x=1010
    for k in('1h','4h','1d','1w'):
        on=k==tf.name; blit(F,sprite({'1h':'1小時','4h':'4小時','1d':'日線','1w':'週線'}[k],27,(10,12,18) if on else C['mute'],1 if on else 0,bg=C['gold'] if on else None,pad=(14,4)),x,TOP/2,1,0,.5); x+=122
    blit(F,sprite(f"{story['date']}  資料 {story.get('source','CoinMarketCap')}",23,C['mute']),W-20,TOP/2,1,1,.5)
    y=TOP+22
    for o,u,al in act:
        if o['t']=='badge': w=E_(u); blit(F,sprite(o['text'],42,(10,12,18),1,bg=C[o['color']],pad=(18,7),rad=10),22-60*(1-w),y,al*w); y+=82
    for a,b,s_ in subs:
        if a<=t<b: u=min((t-a)/.12,1); blit(F,sprite(s_,64,(255,255,255),1,7),W/2,(BOT+34+H)/2+8*(1-u),min(1,.35+u),.5,.5)
    return F
def main():
    a=sys.argv; story=json.load(open(a[1],encoding='utf8')); cues=json.load(open(a[2],encoding='utf8')); B=build(story,cues); end=B[2]
    if '--still' in a:
        k=a.index('--still')
        for s in a[k+1].split(','): cv2.imwrite(f'{a[k+2]}/s{float(s):05.1f}.jpg',frame(story,*B,float(s))[...,::-1],[1,88])
        return
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-i',a[3],'-af','highpass=f=70,loudnorm=I=-15:TP=-1.5:LRA=9,apad','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-ar','48000','-t',f'{end:.3f}','-movflags','+faststart',a[4]],stdin=subprocess.PIPE)
    n=int(end*FPS)
    for i in range(n):
        p.stdin.write(frame(story,*B,i/FPS).tobytes())
        if i%600==0: print(i,'/',n,flush=True)
    p.stdin.close(); assert p.wait()==0; print('DONE',a[4],round(end,1),'s')
if __name__=='__main__': main()
