#!/bin/bash
# 用法: voice.sh script.txt outdir  產生旁白 -> 逐句評分 -> 不清楚的重唸並留較好的一次 -> 重新組合
# 有 ~/bv/me.wav 與 ~/bv/me.txt 時用 Ryder 的聲音，否則用內建女聲
cd ~/bv; export PYTHONUTF8=1; if [ -s me.wav ] && [ -s me.txt ]; then export VOICE_WAV=$HOME/bv/me.wav VOICE_TEXT="$(cat me.txt)" VOICE_SPEED=${VOICE_SPEED:-1.15}; echo VOICE=RYDER; else echo VOICE=BUILTIN; fi; S=$1; O=$2; PY=v/bin/python
$PY -u narrate.py $S $O || $PY -u narrate.py $S $O || exit 1
for R in 1 2; do
 $PY verify.py $S $O 2>/dev/null; $PY pick.py $O $R || break
 $PY -u narrate.py $S $O || $PY -u narrate.py $S $O || exit 1
done
$PY verify.py $S $O 2>/dev/null; $PY pick.py $O final; $PY -u narrate.py $S $O; echo VOICE_DONE
