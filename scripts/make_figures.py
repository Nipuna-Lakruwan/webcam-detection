"""Render dependency-free SVG figures (GitHub-native, double as the social preview).

Reads results/benchmark.json and results/map.json, writes figures/*.svg.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1f2933", "#8a94a6", "#e4e7eb"
CPU_C, MPS_C = "#2563eb", "#d97706"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load(n):
    p = RES / n
    return json.loads(p.read_text()) if p.exists() else None


def grouped_bars(path, title, subtitle, groups, series, ymax, ylabel, note=""):
    W, H = 900, 480
    L, R, T, B = 78, 30, 100, 92
    pw, ph = W - L - R, H - T - B
    gw = pw / len(groups)
    bw = gw * 0.66 / len(series)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="-apple-system,Segoe UI,Roboto,sans-serif">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="36" font-size="22" font-weight="700" fill="{INK}">{esc(title)}</text>',
         f'<text x="{L}" y="60" font-size="14" fill="{MUTED}">{esc(subtitle)}</text>',
         f'<text x="18" y="{T+ph/2}" font-size="12" fill="{MUTED}" transform="rotate(-90 18 {T+ph/2})" text-anchor="middle">{esc(ylabel)}</text>']
    for i in range(6):
        v = ymax * i / 5
        y = T + ph - ph * (v / ymax)
        s.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-R}" y2="{y:.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{L-10}" y="{y+4:.1f}" font-size="12" fill="{MUTED}" text-anchor="end">{v:.0f}</text>')
    for gi, g in enumerate(groups):
        gx = L + gw * gi
        for li, line in enumerate(str(g).split("\n")):
            s.append(f'<text x="{gx+gw/2:.1f}" y="{T+ph+24+li*15}" font-size="13" fill="{INK}" text-anchor="middle">{esc(line)}</text>')
        for si, (lab, color, vals) in enumerate(series):
            v = vals[gi]
            if v is None:
                continue
            x = gx + gw * 0.17 + bw * si
            bh = ph * (min(v, ymax) / ymax)
            y = T + ph - bh
            s.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            s.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" font-size="12" fill="{INK}" text-anchor="middle" font-weight="600">{v:.1f}</text>')
    lx = L
    for lab, color, _ in series:
        s.append(f'<rect x="{lx}" y="{H-26}" width="13" height="13" fill="{color}" rx="2"/>')
        s.append(f'<text x="{lx+19}" y="{H-15}" font-size="13" fill="{INK}">{esc(lab)}</text>')
        lx += 30 + len(lab) * 8
    if note:
        s.append(f'<text x="{W-R}" y="{H-15}" font-size="11" fill="{MUTED}" text-anchor="end">{esc(note)}</text>')
    s.append("</svg>")
    Path(path).write_text("\n".join(s))
    print("wrote", path)


def main():
    bench = load("benchmark.json")
    mp = load("map.json")
    if bench:
        keys = list(bench["runs"])
        groups = [bench["runs"][k]["label"].replace(" ", "\n", 1) for k in keys]
        def fps(dev):
            return [bench["runs"][k]["devices"].get(dev, {}).get("fps_mean") for k in keys]
        grouped_bars(FIG / "fps_by_backend.svg",
                     "Detection speed: CPU vs MPS on an M1",
                     f"Frames per second at batch size 1 · {esc(bench.get('image_source',''))}",
                     groups,
                     [("CPU", CPU_C, fps("cpu")), ("MPS (GPU)", MPS_C, fps("mps"))],
                     ymax=max([v for v in fps('cpu')+fps('mps') if v] + [1]) * 1.25,
                     ylabel="frames per second",
                     note="higher is better")
    if mp:
        keys = list(mp["models"])
        grouped_bars(FIG / "map_by_model.svg",
                     "Accuracy: COCO mAP by model",
                     f"bbox mAP @[.5:.95] on {mp.get('n_images','?')} val2017 images",
                     [mp["models"][k]["label"].replace(" ", "\n", 1) for k in keys],
                     [("mAP", CPU_C, [mp["models"][k]["mAP"] * 100 for k in keys]),
                      ("mAP@50", MPS_C, [mp["models"][k]["mAP50"] * 100 for k in keys])],
                     ymax=100, ylabel="mAP (%)", note="higher is better")


if __name__ == "__main__":
    main()
