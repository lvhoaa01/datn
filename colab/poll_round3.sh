# Theo dõi vòng 3: S=<tên session> bash colab/poll_round3.sh. Mỗi WAIT giây tải log; lần chạy nào xong thì tải summary, log.jsonl,
# final.pkl về results/round3/ và ghi <run>.ok; probe của lượt nào xong thì tải JSON về results/probe5/ và in PROBE.
# Thoát khi TURN (mặc định cả A B C) đã đủ, khi có Traceback, hoặc khi log không đổi qua 12 lần liền.
S=${S:?cần S=<tên session>}; C=~/.local/bin/colab; WAIT=${WAIT:-90}; TURN=${TURN:-"A B C"}
J=$(cd "$(dirname "$0")/.." && pwd); O=$J/results/round3; P=$J/results/probe5; R=/content/jepa
mkdir -p $O $P; prev=""; same=0
get() { timeout ${3:-120} $C download -s $S $R/$1 $2.part >/dev/null 2>&1 && mv $2.part $2; }
while true; do
  left=0
  for t in $TURN; do
    case $t in H|S) n=0;; *) n=$(echo _ABCDE | grep -bo $t | cut -d: -f1);; esac; [ -f $P/probe5_${t}_done ] && continue; left=1
    for f in $J/colab/queue_round3/$n[0-8]_*.sh; do
      [ -f $f ] || continue; case $f in *00_repro.sh) continue;; esac; r=$(basename $f .sh | cut -d_ -f2-); [ -f $O/$r.ok ] && continue
      get results/$r.log $O/$r.log || continue                  # chưa bắt đầu
      get results/${r}_summary.json $O/${r}_summary.json && get results/${r}_log.jsonl $O/${r}_log.jsonl &&
        get results/${r}_final.pkl $O/${r}_final.pkl 900 && touch $O/$r.ok && echo "$(date +%T) xong $r"
    done
    get results/probe5_$t.log $P/probe5_$t.log || continue
    if get results/probe5_${t}_done $P/done_$t.tmp; then
      ok=1; for r in $(grep -o '^[a-z0-9_]* \(encoder\|target_encoder\) vsfc' $P/probe5_$t.log | sed 's/ vsfc//; s/ /__/'); do
        get results_probe5/$r.json $P/$r.json || ok=0; done
      [ $ok = 1 ] && mv $P/done_$t.tmp $P/probe5_${t}_done && echo "$(date +%T) PROBE lượt $t xong"
    fi
  done
  [ -f $O/repro_smoke_jepa_log.jsonl ] || get results/repro_smoke_jepa_log.jsonl $O/repro_smoke_jepa_log.jsonl
  if grep -q Traceback $O/*.log $P/*.log 2>/dev/null; then echo "FAILED $(date +%T)"; grep -h -A2 "Error" $O/*.log $P/*.log | tail -8; exit 1; fi
  [ $left = 0 ] && { echo "DONE $(date +%T)"; exit 0; }
  cur=$(cat $O/*.log $P/*.log 2>/dev/null | wc -l); [ "$cur" = "$prev" ] && same=$((same+1)) || same=0
  [ $same -ge 12 ] && { echo "STALLED $(date +%T)"; exit 2; }
  prev=$cur; sleep $WAIT
done
