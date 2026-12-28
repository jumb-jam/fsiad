"""Parse the positional diagnostics log (per category x defect type x variant, k0=2 and k0=4)."""
import re, sys, pandas as pd
src, out = sys.argv[1], sys.argv[2]
rows, cat, k0, align, cols = [], None, None, None, None
for raw in open(src, encoding="utf-8", errors="ignore"):
    line = re.sub(r"^\s*[\d.]+s\s+\d+\s?", "", raw.rstrip("\n"))
    m = re.match(r"(\w+)\s+\(\d+s\)\s+k0=(\d)\s+alignment ratio ([\d.]+)", line)
    if m:
        cat, k0, align = m.group(1), int(m.group(2)), float(m.group(3)); cols = None; continue
    if cat and line.startswith("variant"):
        cols = line.split()[1:]; continue
    if cat and cols and (line.startswith("all") or line.startswith("type:")):
        p = line.split()
        for v, x in zip(cols, p[1:]):
            rows.append(dict(category=cat, k0=k0, align=align, subset=p[0], variant=v, aupro=float(x)))
    if line.startswith("=== Summary"):
        cat = None
df = pd.DataFrame(rows).drop_duplicates()
df.to_csv(out, index=False)
print(df.groupby(["k0"]).category.nunique(), len(df))
