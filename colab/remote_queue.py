"""Chạy trên Colab TPU (vòng 2): ghép và giải nén data.tar.gz (cache pretrain train/val, dữ liệu probe), rồi chạy nền một
hàng đợi: lần lượt thực thi các file queue/*.sh theo thứ tự tên, ghi queue/<tên>.done khi xong, chờ file mới cho đến khi có
queue/stop. Nhờ vậy thêm được lần chạy mới mà không đụng tới lần đang chạy. Mỗi phiên bản code nằm trong một thư mục riêng
(code_v1, code_v2, ...) để lần chạy đang chờ không bị đổi code giữa chừng. Chạy lại script này sau khi mất phiên: lần
chạy đã có summary được bỏ qua, lần dở dang resume từ checkpoint."""
import glob
import hashlib
import os
import subprocess
import tarfile

W = "/content/jepa"
RUNNER = """
while [ ! -f queue/stop ]; do
  next=""
  for f in $(ls queue/*.sh 2>/dev/null | sort); do [ -f "$f.done" ] || { next=$f; break; }; done
  if [ -n "$next" ]; then bash "$next"; echo $? > "$next.done"; else sleep 5; fi
done
"""


def md5(path):
    """md5 của một file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def prepare():
    """Ghép part_*, kiểm md5 với data.md5, giải nén."""
    if os.path.exists(f"{W}/cache/meta.json") and os.path.exists(f"{W}/probe_data/probe_data.pkl"):
        return
    parts = sorted(glob.glob(f"{W}/part_*"))
    with open(f"{W}/data.tar.gz", "wb") as g:
        for p in parts:
            with open(p, "rb") as f:
                g.write(f.read())
    want = open(f"{W}/data.md5").read().split()[0]
    assert md5(f"{W}/data.tar.gz") == want, f"md5 dữ liệu sai ({len(parts)} phần)"
    with tarfile.open(f"{W}/data.tar.gz") as t:
        t.extractall(W, filter="data")
    for p in parts + [f"{W}/data.tar.gz"]:
        os.remove(p)


prepare()
for d in ("results", "queue"):
    os.makedirs(f"{W}/{d}", exist_ok=True)
for line in open(f"{W}/code.md5"):
    want, name = line.split()
    assert md5(f"{W}/{name}") == want, f"md5 {name} sai"
running = subprocess.run(["pgrep", "-f", "jepa_queue_runner"], capture_output=True, text=True).stdout.split()
if running:
    print("hàng đợi đang chạy sẵn", running)
else:
    subprocess.Popen(["bash", "-c", RUNNER, "jepa_queue_runner"], cwd=W, start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("đã mở hàng đợi")
print(sorted(os.listdir(W)), sorted(os.listdir(f"{W}/queue")), sorted(os.listdir(f"{W}/cache")))
