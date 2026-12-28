# usage: narrate.py script.txt outdir   (one spoken line per row; resumable)
import sys,os,re,json,time,math,gc,ctypes,logging,warnings; warnings.filterwarnings('ignore')
B=os.path.expanduser('~/bv'); R=B+'/repo'; SRC,OUT=map(os.path.abspath,sys.argv[1:3]); os.makedirs(OUT,exist_ok=True); os.makedirs(B+'/fst',exist_ok=True)
sys.path[:0]=[R,R+'/third_party/Matcha-TTS']; os.chdir(R)
import torch,torchaudio,soundfile as sf,numpy as np,single_inference as S
from tn.chinese.normalizer import Normalizer
from cosyvoice.utils.file_utils import load_wav
from cosyvoice.transformer.attention import RelPositionMultiHeadedAttention as A
logging.disable(50); torch.set_num_threads(os.cpu_count()); torch.set_grad_enabled(False)
trim=lambda:(gc.collect(),ctypes.CDLL('libc.so.6').malloc_trim(0))
PW=os.environ.get('VOICE_WAV',B+'/p8.wav'); PT=os.environ.get('VOICE_TEXT','在密碼學中，加密是將明文資訊改變為難以讀取的密文內容，使之不可讀的方法。')
MAX=2200
def fwd(self,query,key,value,mask=torch.ones((0,0,0),dtype=torch.bool),pos_emb=torch.empty(0),cache=torch.zeros((0,0,0,0))):
    # same result as the original, without recomputing positions or copying the cache per token
    q,k,v=self.forward_qkv(query,key,value); q=q.transpose(1,2); n=k.size(2)
    if cache.size(0)==0 or cache.size(2)==0:
        self._n=0
        if getattr(self,'_K',None) is None: self._K=torch.zeros(1,self.h,MAX,self.d_k); self._V=self._K.clone(); self._P=None
    s=self._n; self._K[:,:,s:s+n]=k; self._V[:,:,s:s+n]=v; self._n=T=s+n; k=self._K[:,:,:T]; v=self._V[:,:,:T]
    u=(q+self.pos_bias_u).transpose(1,2); w=(q+self.pos_bias_v).transpose(1,2); ac=u@k.transpose(-2,-1)
    if n==1 and T>1:
        if self._P is None:
            pos=torch.arange(MAX-1,-1,-1.)[:,None]; d=self.h*self.d_k; div=torch.exp(torch.arange(0,d,2.)*-(math.log(10000.)/d))
            pe=torch.zeros(MAX,d); pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
            self._P=self.linear_pos(pe[None]).view(1,MAX,self.h,self.d_k).transpose(1,2).contiguous()
        bd=w@self._P[:,:,-T:].transpose(-2,-1)
    else:
        bd=w@self.linear_pos(pos_emb).view(pos_emb.size(0),-1,self.h,self.d_k).transpose(1,2).transpose(-2,-1)
        if ac.shape!=bd.shape: bd=self.rel_shift(bd)
    return self.forward_attention(v,(ac+bd)/math.sqrt(self.d_k),mask),k[...,:0]
t0=time.time(); cv=S.CustomCosyVoice(B+'/model'); f=cv.frontend; m=cv.model
torch.quantization.quantize_dynamic(m.llm,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
for x in m.llm.llm.modules():
    if isinstance(x,A): x.forward=fwd.__get__(x)
fl=m.flow.inference
def flow(*a,**k):
    with torch.autocast('cpu',dtype=torch.bfloat16): return fl(*a,**k).float()
object.__setattr__(m.flow,'inference',flow); trim()
f.zh_tn_model=Normalizer(cache_dir=B+'/fst',remove_erhua=False,full_to_half=False,traditional_to_simple=False,remove_interjections=False)
g=S.G2PWConverter(); nz=lambda s:S.get_bopomofo_rare(f.text_normalize_new(s).translate(str.maketrans('万点两亿','萬點兩億')),g)
L=[x.strip() for x in open(SRC,encoding='utf8') if x.strip()]; N=[nz(x) for x in L]
base=f.frontend_zero_shot('好。',nz(PT),load_wav(PW,16000)); del g,f.speech_tokenizer_session,f.campplus_session; trim()
print('ready',round(time.time()-t0),'s',len(L),'lines',flush=True); cues=[]; pos=0; full=[]; GAP=.28; bad=[]
for i,(x,b) in enumerate(zip(L,N)):
    p=f'{OUT}/{i:03d}.wav'; h=p+'.txt'; units=len(re.findall(r'[\u4e00-\u9fff]',x))+.8*len(re.findall(r'[A-Za-z0-9]',x))
    if not(os.path.exists(h) and open(h,encoding='utf8').read()==x):
        t=time.time(); best=None
        for k in range(3):
            torch.manual_seed(7+k); inp={a:(c.clone() if torch.is_tensor(c) else c) for a,c in base.items()}; inp['text'],inp['text_len']=f._extract_text_token(b)
            o=m.inference(**inp)['tts_speech'][0].numpy(); r=len(o)/22050/max(units,3)
            if best is None or abs(r-.24)<abs(best[0]-.24): best=(r,o)
            if .15<=r<=.36: break
        sf.write(p,best[1],22050); open(h,'w',encoding='utf8').write(x); trim()
        print(i,b,f'| {len(best[1])/22050:.1f}s audio, {time.time()-t:.0f}s, tries {k+1}',flush=True)
        if not .15<=best[0]<=.36: bad.append(i)
    o,_=sf.read(p,dtype='float32'); d=len(o)/22050; cues.append(dict(i=i,text=x,start=round(pos,3),end=round(pos+d,3))); full+=[o,np.zeros(int(GAP*22050),'float32')]; pos+=d+int(GAP*22050)/22050
sf.write(OUT+'/narration.wav',np.concatenate(full),22050); json.dump(cues,open(OUT+'/cues.json','w',encoding='utf8'),ensure_ascii=False,indent=1)
print('DONE audio',round(pos,1),'s total',round(time.time()-t0),'s; check lines',bad)
