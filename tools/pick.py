"""voice.sh 內部使用：比較本次與上次保留的版本，留較好的；挑出最不清楚的句子換 seed 重唸。"""
import sys,json,os,shutil,statistics as st
O,R=sys.argv[1:3]; S=json.load(open(O+'/scores.json')); J=[a+1.5*max(0,.85-b) for a,b in S]; B=O+'/best.json'; best=json.load(open(B)) if os.path.exists(B) else [9e9]*len(J)
for i,j in enumerate(J):
    w=f'{O}/{i:03d}.wav'
    if j<=best[i]: best[i]=j; shutil.copy(w,w+'.best')
    else: shutil.copy(w+'.best',w)
json.dump(best,open(B,'w')); print('平均',round(st.mean(best),2),'最差',round(max(best),2))
if R=='final': sys.exit()
q=sorted(range(len(best)),key=lambda i:-best[i])[:max(1,round(len(best)*.3))]; q=[i for i in q if best[i]>st.median(best)+.15]
if not q: sys.exit(1)
for i in q: w=f'{O}/{i:03d}.wav'; open(w+'.seed','w').write(str(7+100*int(R))); os.remove(w+'.txt')
print('重唸',q)
