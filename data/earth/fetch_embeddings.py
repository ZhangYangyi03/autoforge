
import urllib.request, os, sys, time, json
OUT = r"D:\Users\china\Desktop\项目_开发\autoforge\data\earth"
DS = {"TIPSv2": ("Major-TOM/Core-S2RGB-249k-TIPSv2", "TIPSv2_b14_crop_384x384.parquet", 815473248),
      "Qwen3VL": ("Major-TOM/Core-S2RGB-249k-Qwen3-VL-Embedding", "Qwen3VL_2B_crop_384x384.parquet", 1973000000)}
def url_of(ds, fn):
    return ("https://www.modelscope.cn/api/v1/datasets/%s/repo?Revision=master&FilePath=%s" % (ds, fn))
def fetch(name):
    ds, fn, size = DS[name]
    dst = os.path.join(OUT, fn)
    have = os.path.getsize(dst) if os.path.exists(dst) else 0
    if have >= size:
        print("[skip] %s complete %d" % (fn, have), flush=True); return
    req = urllib.request.Request(url_of(ds, fn), headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=%d-" % have})
    t0 = time.time(); n = have
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "ab") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk: break
            f.write(chunk); n += len(chunk)
            if n % (50 << 20) < (1 << 20):
                el = time.time() - t0 or 1
                print("[%s] %.1f/%.1f MB  %.2f MB/s" % (fn, n/1e6, size/1e6, (n-have)/1e6/el), flush=True)
    print("[done] %s %d" % (fn, os.path.getsize(dst)), flush=True)
for name in sys.argv[1:] or ["TIPSv2"]:
    fetch(name)
