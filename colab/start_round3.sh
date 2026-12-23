# Khởi động vòng 3 trên một session Colab đã có trong colab CLI: S=<tên session> bash colab/start_round3.sh
# Tải dữ liệu, code_v4 và hàng đợi lên (4 luồng), kiểm md5, rồi mở hàng đợi bằng remote_queue.py.
S=${S:?cần S=<tên session>}; export S; C=~/.local/bin/colab; R=/content/jepa; J=$(cd "$(dirname "$0")/.." && pwd)
cd $J/colab || exit 1
T=$(mktemp -d); python -I make_queue3.py > $T/runs.txt
printf '%s\n' 'import os' 'for d in ("code_v4", "queue", "results"):' '    os.makedirs(f"/content/jepa/{d}", exist_ok=True)' > $T/mk.py
timeout 170 $C exec -s $S -f $T/mk.py >/dev/null 2>&1 || { echo "không nối được session $S"; exit 1; }
(cd $J/src && for f in jepa.py probe.py; do echo "$(md5sum < $f | cut -d' ' -f1)  code_v4/$f"; done) > $T/code.md5
up() { for i in 1 2 3 4 5; do timeout 170 ~/.local/bin/colab upload -s $S "$1" "$2" >/dev/null 2>&1 && { echo "ok $1"; return 0; }; sleep 2; done; echo "FAIL $1"; return 1; }
export -f up
{ for f in $J/data/upload/part_*; do echo "$f $R/$(basename $f)"; done
  for f in jepa.py probe.py; do echo "$J/src/$f $R/code_v4/$f"; done
  echo "$T/code.md5 $R/code.md5"; echo "$J/data/upload/data.md5 $R/data.md5"
  for q in queue_round3/*.sh; do echo "$q $R/queue/$(basename $q)"; done; } | xargs -P 4 -L 1 bash -c 'up "$0" "$1"' > $T/upload.log 2>&1
grep FAIL $T/upload.log && exit 1
timeout 170 $C exec -s $S -f remote_queue.py 2>&1 | tail -5
echo "started $(date +%T); RUNS: $(cat $T/runs.txt)"
