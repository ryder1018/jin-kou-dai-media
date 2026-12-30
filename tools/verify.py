"""逐句用 whisper-small 對照講稿評分。用法: verify.py script.txt outdir [--worst 0.3]
score 越低越清楚；tail 是「唸完就結束」的把握度，低代表句尾有殘音。輸出需要重唸的行號，並寫 outdir/scores.json"""
import sys,json,os,glob,re,torch,librosa,warnings; warnings.filterwarnings('ignore')
from transformers import WhisperProcessor,WhisperForConditionalGeneration
torch.set_num_threads(os.cpu_count()); torch.set_grad_enabled(False)
M='openai/whisper-small'; pr=WhisperProcessor.from_pretrained(M,language='zh',task='transcribe'); m=WhisperForConditionalGeneration.from_pretrained(M).eval()
def score(wav,text):
    a,_=librosa.load(wav,sr=16000); f=pr(a,sampling_rate=16000,return_tensors='pt').input_features
    t=pr.tokenizer(text).input_ids; x=torch.tensor([t]); lp=m(f,decoder_input_ids=x[:,:-1]).logits.log_softmax(-1)[0]; g=lp[range(len(t)-1),t[1:]]
    return round(float(-g[3:-1].mean()),3),round(float(g[-1].exp()),3)
if __name__=='__main__':
    L=[x.strip() for x in open(sys.argv[1],encoding='utf8') if x.strip()]; O=sys.argv[2]; R=[]
    for i,x in enumerate(L):
        s=score(f'{O}/{i:03d}.wav',re.sub(r'\[:.*?\]','',x)); R.append(s); print(i,*s,x[:16],flush=True)
    json.dump(R,open(O+'/scores.json','w'))
