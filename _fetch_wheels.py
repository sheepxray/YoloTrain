import sys, re, urllib.request, urllib.parse, subprocess, pathlib
base = pathlib.Path(__file__).parent / "wheels"
base.mkdir(exist_ok=True)
py = sys.executable

def vkey(v):
    return [int(x) for x in re.findall(r"\d+", v)[:3]] + [0, 0, 0]

for pkg in sys.argv[1:]:
    url = "https://pypi.tuna.tsinghua.edu.cn/simple/%s/" % pkg
    try:
        html = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pip"}), timeout=20).read().decode("utf-8", "replace")
    except Exception as e:
        print("INDEX FAIL", pkg, e); continue
    links = re.findall(r'href="([^"#]+)#[^"]*"[^>]*>([^<]+)<', html)
    cands = []
    for href, name in links:
        if not name.endswith(".whl"): continue
        if not name.lower().replace("-", "_").startswith(pkg.lower().replace("-", "_") + "_"): continue
        low = name.lower()
        if ("py3-none-any" in low) or ("py2.py3-none-any" in low) or ("cp311" in low and "win_amd64" in low) or ("abi3" in low and "win_amd64" in low):
            m = re.match(r".*?-(\d[^-]+)-", name)
            if m: cands.append((vkey(m.group(1)), name, href))
    if not cands:
        print("NO CAND", pkg); continue
    cands.sort()
    _, name, href = cands[-1]
    u = urllib.parse.urljoin(url, href)
    dest = base / name
    if not dest.exists():
        try:
            data = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "pip"}), timeout=60).read()
            dest.write_bytes(data)
        except Exception as e:
            print("DL FAIL", pkg, e); continue
    print(pkg, "->", name, dest.stat().st_size, flush=True)
    subprocess.run([py, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", "--progress-bar", "off", str(dest)])
