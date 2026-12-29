"""把 CoinMarketCap get_market_data_info(history_mode=all) 存下的檔案轉成 chart.py 的 data。
用法: from cmc import bars; data={'4h':bars('4h結果.txt'),'1d':bars('1d結果.txt')}
注意: 1h/4h 的 volume 是滾動 24 小時總量，不是單根成交量，不可當量能解讀或畫圖；只有 1d 可用。"""
import json
def bars(path):
    j,_=json.JSONDecoder().raw_decode(open(path,encoding='utf8').read()); v=list(j['coin_market_data_response'].values())[0]; h=v['historical_prices']
    c=[h['columns'].index(k) for k in('time','open','high','low','close','volume')]; return [[b[c[0]]]+[float(b[i]) for i in c[1:]] for b in h['bars']]
