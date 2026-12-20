"""Kriteria promosi v2 (challenger) -> champion dan tabel perbandingan v1 vs v2 (tanpa torch)."""
from __future__ import annotations

EPS = 1e-9


def decide_promotion(champion: dict, challenger: dict, cfg: dict) -> dict:
    """Lolos jika F1-macro naik >= min_gain_new pada foto kelompok (new_test) DAN
    turun <= max_drop_v1 pada data uji v1. `champion`/`challenger`: {"new_test_f1", "v1_test_f1"}."""
    gain = challenger["new_test_f1"] - champion["new_test_f1"]
    drop = champion["v1_test_f1"] - challenger["v1_test_f1"]
    gain_ok = gain >= cfg["min_gain_new"] - EPS
    drop_ok = drop <= cfg["max_drop_v1"] + EPS
    gain_dir = "naik" if gain >= 0 else "turun"
    drop_dir = "turun" if drop >= 0 else "naik"
    gain_msg = (f"F1 foto kelompok {gain_dir} {abs(gain) * 100:.1f} poin "
                f"(syarat naik >= {cfg['min_gain_new'] * 100:.0f}): {'LOLOS' if gain_ok else 'GAGAL'}")
    drop_msg = (f"F1 uji v1 {drop_dir} {abs(drop) * 100:.1f} poin "
                f"(syarat turun <= {cfg['max_drop_v1'] * 100:.0f}): {'LOLOS' if drop_ok else 'GAGAL'}")
    reasons = [gain_msg, drop_msg]
    return {"promote": bool(gain_ok and drop_ok), "gain_new_test": gain, "drop_v1_test": drop,
            "gain_ok": bool(gain_ok), "drop_ok": bool(drop_ok), "reasons": reasons}


def render_comparison_md(report: dict, run_links: dict | None = None) -> str:
    """Tabel metrik v1 vs v2 + keputusan, siap ditempel ke README/laporan."""
    ch, cr = report["champion"], report["challenger"]
    rows = [
        ("F1-macro foto kelompok (sesi 4-5)", "new_test_f1"),
        ("Akurasi foto kelompok (sesi 4-5)", "new_test_acc"),
        ("F1-macro uji v1 (data publik)", "v1_test_f1"),
        ("Akurasi uji v1 (data publik)", "v1_test_acc"),
        ("F1-macro gabungan (info)", "combined_f1"),
    ]
    lines = [
        f"| Metrik | v{ch['version']} (champion) | v{cr['version']} (challenger) | Selisih |",
        "|---|---|---|---|",
    ]
    for label, key in rows:
        a, b = ch["scores"][key], cr["scores"][key]
        lines.append(f"| {label} | {a:.4f} | {b:.4f} | {(b - a) * 100:+.1f} poin |")
    d = report["decision"]
    out = ["\n".join(lines), "", "**Keputusan:** " + ("DIPROMOSIKAN" if d["promote"] else "TIDAK dipromosikan")]
    out += [f"- {r}" for r in d["reasons"]]
    if run_links:
        out += ["", "**Run MLflow:**"] + [f"- {k}: {v}" for k, v in run_links.items()]
    return "\n".join(out) + "\n"
