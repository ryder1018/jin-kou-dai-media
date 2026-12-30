"""voice.sh 內部使用：比較本次與上次保留的版本，留較好的；挑出最不清楚的句子換 seed 重唸。"""
import sys,json,os,shutil,statistics as st
O,R=sys.argv[1:3]; S=json.load(open(O+'/scores.json')); J=[a+1.5*max(0,.85-b) for a,b in S]; B=O+'/best.json'; T=[open(f'{O}/{i:03d}.wav.txt',encoding='utf8').read() for i in range(len(J))]; old=json.load(open(B)) if os.path.exists(B) else []; best=[old[i][0] if i<len(old) and isinstance(old[i],list) and old[i][1]==T[i] else 9e9 for i in range(len(J))]  # 句子改過就不沿用舊錄音
for i,j in enumerate(J):
    w=f'{O}/{i:03d}.wav'
    if j<=best[i]: best[i]=j; shutil.copy(w,w+'.best')
    else: shutil.copy(w+'.best',w)
json.dump([[b,t] for b,t in zip(best,T)],open(B,'w'),ensure_ascii=False); print('平均',round(st.mean(best),2),'最差',round(max(best),2))
if R=='final': sys.exit()
q=sorted(range(len(best)),key=lambda i:-best[i])[:max(1,round(len(best)*.3))]; q=[i for i in q if best[i]>st.median(best)+.15]
if not q: sys.exit(1)
for i in q: w=f'{O}/{i:03d}.wav'; open(w+'.seed','w').write(str(7+100*int(R))); os.remove(w+'.txt')
print('重唸',q)
