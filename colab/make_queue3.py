"""Sinh hàng đợi vòng 3 (queue_round3/*.sh): mọi cấu hình không có Hybrid còn thiếu, chia 3 lượt, mỗi lượt trọn một seed
rồi probe luôn. Dừng sau lượt nào cũng có bảng đủ cấu hình ở số seed đó. Lần chạy đã tải về đủ (results/round3/<run>.ok)
được bỏ qua, nên mất phiên thì chạy lại script này rồi mở lại hàng đợi.

  lượt S, seed 0: SIGReg đã sửa (gom cả batch), xếp trước các lượt khác
  lượt A, seed 0: JEPA ghép cả 3 cách và hai bản SIGReg đầu (nhóm theo vị trí, bị lỗi, đã chạy, không chạy thêm seed)
  lượt B, seed 1 và lượt C, seed 2: bảy cấu hình không có SIGReg

  lượt H (chỉ khi đặt biến môi trường HYBRID=1), seed 0, 1, 2: Hybrid ghép cả 3 cách tối ưu, xếp trước các lượt khác
  lượt E (cùng biến HYBRID=1), seed 1, 2: ba bản Hybrid mới có seed 0, xếp sau cùng

Chạy: python -I colab/make_queue3.py   (in ra danh sách RUNS cho poll_round3.sh)
"""
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, DONE = os.path.join(HERE, "queue_round3"), os.path.join(HERE, "..", "results", "round3")
COMMON = "--cache cache --out results --steps 20000 --eval-every 2000 --log-every 500 --save-final"
CONFIGS = {                                    # tên lần chạy (chưa có seed): tham số khác mặc định
    "mlm_bert": "--config mlm --warmup 2000 --mlm-head bert",
    "main_jepa": "--config jepa --warmup 2000",
    "jepa_warmup4000": "--config jepa --warmup 4000",
    "jepa_target_avg4": "--config jepa --warmup 2000 --target-layers 4",
    "jepa_target_instnorm": "--config jepa --warmup 2000 --target-norm instance",
    "jepa_all3": "--config jepa --warmup 4000 --target-layers 4 --target-norm instance",
    "jepa_sigreg": "--config jepa --warmup 2000 --sigreg 0.05 --sigreg-group position",
    "jepa_sigreg_batch": "--config jepa --warmup 2000 --sigreg 0.05 --sigreg-group batch",
    "data2vec": "--config data2vec --warmup 2000 --mlm-head bert",
    "data2vec_sigreg": "--config data2vec --warmup 2000 --mlm-head bert --sigreg 0.05 --sigreg-group position",
    "data2vec_sigreg_batch": "--config data2vec --warmup 2000 --mlm-head bert --sigreg 0.05 --sigreg-group batch"}
SEEDS = [n for n in CONFIGS if "sigreg" not in n]
HYBRID = ("hybrid_bert_all3", "--config hybrid --warmup 4000 --target-layers 4 --target-norm instance --mlm-head bert")
HYBRID_REST = [("hybrid_bert_warmup4000", "--config hybrid --warmup 4000 --mlm-head bert"),
               ("hybrid_bert_instnorm", "--config hybrid --warmup 2000 --target-norm instance --mlm-head bert"),
               ("hybrid_data2vec_bert", "--config hybrid_data2vec --warmup 2000 --mlm-head bert")]
TURNS = {"S": (0, ["jepa_sigreg_batch", "data2vec_sigreg_batch"]), "A": (0, ["jepa_sigreg", "data2vec_sigreg", "jepa_all3"]),
         "B": (1, SEEDS), "C": (2, SEEDS)}


def main():
    """Ghi các file .sh và in danh sách lần chạy theo thứ tự."""
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "*.sh")):
        os.remove(f)

    def write(name, text):
        """Ghi một file lệnh vào hàng đợi."""
        with open(os.path.join(OUT, name + ".sh"), "w", encoding="utf-8") as g:
            g.write(text + "\n")
    write("00_repro", "python -u code_v4/jepa.py --cache cache --out results --config jepa --steps 300 --warmup 30 "
          "--eval-every 100 --log-every 50 --no-ckpt --run repro_smoke_jepa > results/repro_smoke_jepa.log 2>&1")
    jobs = [(t, letter, [(n, CONFIGS[n], seed) for n in names]) for t, (letter, (seed, names)) in enumerate(TURNS.items())]
    if os.environ.get("HYBRID") == "1":
        jobs.insert(0, ("0", "H", [(*HYBRID, seed) for seed in (0, 1, 2)]))
        jobs.append(("5", "E", [(n, flags, seed) for seed in (1, 2) for n, flags in HYBRID_REST]))
    order = []
    for t, letter, items in jobs:
        runs, k = [], 5 if letter == "H" else int(t in (0, "5"))
        for i, (n, flags, seed) in enumerate(items):
            run = f"{n}_s{seed}"
            if os.path.exists(os.path.join(DONE, run + ".ok")):
                continue
            runs.append(run)
            write(f"{t}{i + k}_{run}", f"[ -f results/{run}_summary.json ] || python -u code_v4/jepa.py {COMMON} {flags} "
                  f"--seed {seed} --run {run} >> results/{run}.log 2>&1")
        if runs:                                  # chỉ probe encoder: target encoder luôn cho số gần trùng
            ck = " ".join(f"results/{r}_final.pkl" for r in runs)
            write(f"{t}9_probe_{letter}", f"CK=\"\"; for f in {ck}; do [ -f $f ] && CK=\"$CK $f\"; done\n"
                  "python -u -c \"import sys; sys.path.insert(0, 'code_v4'); import probe; f = probe.encoders_of; "
                  "probe.encoders_of = lambda c: (lambda r: (r[0], r[1][:1]))(f(c)); probe.main()\" --ckpt $CK "
                  f"--data probe_data/probe_data.pkl --out results_probe5 --batch 512 > results/probe5_{letter}.log 2>&1\n"
                  f"echo done > results/probe5_{letter}_done")
        order += runs
    print(" ".join(order))


if __name__ == "__main__":
    main()
