"""
ADIM 2 — Veriyi işle ve HASTA BAZLI olarak eğitim / doğrulama / test diye ayır.

Neden hasta bazlı?
  Aynı hastanın birden fazla MR kesiti var. Kesitleri rastgele bölersek aynı hastanın
  bir kesiti eğitimde, komşu kesiti testte olur ve model "ezberlediği" hastayı tanır.
  Biz hastaları bölüyoruz: test setindeki hastaları model eğitim boyunca HİÇ görmez.

Yapılanlar:
  1) Her .mat dosyasından MR görüntüsü, tümör maskesi, tümör tipi ve hasta no okunur
  2) Görüntüler 256x256'ya küçültülür, parlaklık 0-255 aralığına normalize edilir
  3) Hastalar %70 eğitim, %15 doğrulama, %15 test olarak ayrılır
  4) veri/islenmis/{egitim,dogrulama,test}.npz dosyalarına kaydedilir

Kullanım:
  python veri_hazirla.py
"""
import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için

TUMOR_TIPLERI = {1: "meningiom", 2: "gliom", 3: "hipofiz"}


def mat_oku(yol: Path):
    """MATLAB v7.3 (.mat = HDF5) dosyasını okur. h5py diziyi devrik okuduğu için .T alıyoruz."""
    with h5py.File(yol, "r") as f:
        cj = f["cjdata"]
        goruntu = np.array(cj["image"]).T.astype(np.float32)
        maske = np.array(cj["tumorMask"]).T.astype(np.uint8)
        etiket = int(np.array(cj["label"]).item())
        pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).flatten())
    return goruntu, maske, etiket, pid


def normalize(goruntu: np.ndarray) -> np.ndarray:
    """Aşırı parlak/karanlık %0.5'lik uçları kırp, 0-255 aralığına getir."""
    alt, ust = np.percentile(goruntu, (0.5, 99.5))
    goruntu = np.clip(goruntu, alt, ust)
    goruntu = (goruntu - alt) / max(ust - alt, 1e-6)
    return (goruntu * 255).astype(np.uint8)


def yeniden_boyutlandir(goruntu: np.ndarray, maske: np.ndarray, boyut: int):
    g = Image.fromarray(goruntu).resize((boyut, boyut), Image.BILINEAR)
    m = Image.fromarray(maske * 255).resize((boyut, boyut), Image.NEAREST)
    return np.array(g), (np.array(m) > 127).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description="MR verisini işler ve hasta bazlı böler.")
    p.add_argument("--kaynak", default="veri/ham/mat")
    p.add_argument("--hedef", default="veri/islenmis")
    p.add_argument("--boyut", type=int, default=256)
    p.add_argument("--tohum", type=int, default=42, help="Rastgelelik tohumu (aynı bölme için)")
    args = p.parse_args()

    dosyalar = sorted(Path(args.kaynak).glob("*.mat"), key=lambda x: int(x.stem))
    if not dosyalar:
        raise SystemExit(f"'{args.kaynak}' içinde .mat dosyası yok. Önce: python veri_indir.py")

    goruntuler, maskeler, etiketler, pidler, kimlikler = [], [], [], [], []
    for i, yol in enumerate(dosyalar, 1):
        g, m, e, pid = mat_oku(yol)
        g, m = yeniden_boyutlandir(normalize(g), m, args.boyut)
        goruntuler.append(g)
        maskeler.append(m)
        etiketler.append(e)
        pidler.append(pid)
        kimlikler.append(int(yol.stem))
        if i % 250 == 0 or i == len(dosyalar):
            print(f"\r  İşlendi: {i}/{len(dosyalar)}", end="", flush=True)
    print()

    goruntuler = np.stack(goruntuler)
    maskeler = np.stack(maskeler)
    etiketler = np.array(etiketler, dtype=np.uint8)
    pidler = np.array(pidler)
    kimlikler = np.array(kimlikler, dtype=np.int32)

    # --- Hasta bazlı bölme ---
    hastalar = sorted(set(pidler))
    random.Random(args.tohum).shuffle(hastalar)
    n = len(hastalar)
    n_egitim, n_dogrulama = int(n * 0.70), int(n * 0.15)
    gruplar = {
        "egitim": set(hastalar[:n_egitim]),
        "dogrulama": set(hastalar[n_egitim:n_egitim + n_dogrulama]),
        "test": set(hastalar[n_egitim + n_dogrulama:]),
    }

    hedef = Path(args.hedef)
    hedef.mkdir(parents=True, exist_ok=True)
    print(f"Toplam {len(goruntuler)} kesit, {n} hasta.")
    for ad, grup in gruplar.items():
        secim = np.array([p in grup for p in pidler])
        np.savez_compressed(
            hedef / f"{ad}.npz",
            goruntuler=goruntuler[secim],
            maskeler=maskeler[secim],
            etiketler=etiketler[secim],
            pidler=pidler[secim],
            kimlikler=kimlikler[secim],
        )
        tipler = Counter(TUMOR_TIPLERI[e] for e in etiketler[secim])
        print(f"  {ad:10s}: {len(grup):3d} hasta, {secim.sum():4d} kesit  {dict(tipler)}")

    # Güvenlik kontrolü: hiçbir hasta iki gruba birden girmemeli
    assert not (gruplar["egitim"] & gruplar["test"]) and not (gruplar["egitim"] & gruplar["dogrulama"])
    print(f"Kaydedildi: {hedef.resolve()}")


if __name__ == "__main__":
    main()
