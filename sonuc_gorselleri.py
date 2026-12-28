"""
VİDEO GÖRSELLERİ (devamı) — "Ve işte sonuç!" bölümü.

video_gorselleri.py ile aynı stil ve boyut (1080x1920, 9:16). Eğitilmiş model, eğitimde
HİÇ GÖRMEDİĞİ test hastaları üzerinde burada gerçekten çalıştırılır; sonuçlar elle çizilmez.

  5_soru.png            Görülmemiş hastanın MR'ı: "Model bulabilecek mi?"
  6_sonuc.png           Aynı MR, modelin işaretlediği tümör (5 ile aynı yerleşim: videoda
                        5'ten 6'ya geçince tümör "beliriyor")
  7_karsilastirma.png   Aynı MR, model tahmini + uzmanın çizdiği gerçek sınır
  8_diger_hastalar.png  6 farklı görülmemiş hasta (tahmin.py ile aynı rastgele seçim)

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe sonuc_gorselleri.py
  .venv\\Scripts\\python.exe sonuc_gorselleri.py --kesit 223   # ana görseldeki kesiti değiştir
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import video_gorselleri as vg
from tahmin import TUMOR_TIPLERI, dice_skoru, model_yukle, tahmin_et

W, KB = vg.W, vg.KENAR_BOSLUGU
UZMAN = vg.CAMGOBEGI_ACIK          # uzmanın çizdiği gerçek sınır (açık camgöbeği çizgi)
BUYUK, BX, BY = 960, 60, 390       # ana MR karesi: 5, 6 ve 7'de birebir aynı yerde


def ust_baslik(ax, etiket, baslik, alt_baslik):
    """vg.baslik_ciz ile aynı yerleşim, ama 'ADIM x/4' yerine serbest etiket."""
    vg.kutu(ax, KB, 122, 10, 40, 5, vg.CAMGOBEGI)
    vg.yazi(ax, KB + 28, 155, etiket, 34, "semibold", vg.CAMGOBEGI_ACIK)
    vg.yazi(ax, KB - 4, 258, baslik, 84, "bold", vg.METIN, maks_genislik=W - 2 * KB)
    vg.yazi(ax, KB, 326, alt_baslik, 42, "regular", vg.SOLUK, maks_genislik=W - 2 * KB)


def uzman_cizgisi(ax, maske, x0, y0, boyut):
    n = maske.shape[0]
    xs = x0 + (np.arange(n) + 0.5) * boyut / n
    ys = y0 + (np.arange(n) + 0.5) * boyut / n
    olcek = boyut / 240
    ax.contour(xs, ys, maske.astype(float), levels=[0.5], colors=[UZMAN],
               linewidths=vg.px(2.4 * olcek), zorder=5.5)


def cip(ax, x, y, metin, boyut=24, agirlik="semibold", sag=False):
    """Görüntü üstünde yarı saydam siyah etiket. (x, y) = etiketin sol (sag=True ise sağ) üst köşesi."""
    t = vg.yazi(ax, x + (-12 if sag else 12), y + 30, metin, boyut, agirlik, vg.METIN,
                ha="right" if sag else "left", zorder=8)
    g = vg.genislik(ax, t)
    vg.kutu(ax, x - g - 24 if sag else x, y, g + 24, 40, 12, "#000000", alpha=0.62, z=7)


def kartlar(ax, ky, liste):
    """video_gorselleri.py'deki alt kartlarla aynı stil: (üst yazı, büyük değer, alt yazı)."""
    kh, kw = 190, (W - 2 * KB - 24) / 2
    for k, (ust, deger, alt) in enumerate(liste):
        x0 = KB + k * (kw + 24)
        vg.kutu(ax, x0, ky, kw, kh, 22, vg.PANEL, kenar_renk=vg.KENAR, lw=2, z=2)
        vg.yazi(ax, x0 + 32, ky + 54, ust, 30, "semibold", vg.SOLUK, maks_genislik=kw - 64)
        vg.yazi(ax, x0 + 30, ky + 122, deger, 56, "bold", vg.METIN, maks_genislik=kw - 60)
        vg.yazi(ax, x0 + 32, ky + 164, alt, 28, "regular", vg.SONUK, maks_genislik=kw - 64)


def main() -> None:
    p = argparse.ArgumentParser(description="'İşte sonuç' video görselleri (1080x1920).")
    p.add_argument("--kesit", type=int, default=2200,
                   help="Ana görseldeki kesitin kimliği (test setinden olmalı)")
    p.add_argument("--tohum", type=int, default=7, help="8. görseldeki hasta seçimi (tahmin.py ile aynı)")
    args = p.parse_args()

    kok = Path(__file__).resolve().parent
    cikti = kok / "ciktilar" / "video_gorselleri"
    cikti.mkdir(parents=True, exist_ok=True)

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_yukle(str(kok / "ciktilar" / "en_iyi_model.pt"), cihaz)
    d = np.load(kok / "veri" / "islenmis" / "test.npz")
    G, M, E, P, K = d["goruntuler"], d["maskeler"], d["etiketler"], d["pidler"], d["kimlikler"]
    test = vg.test_oku(kok)
    n_hasta = test["hasta"] if test else len(set(P.tolist()))

    eslesme = np.where(K == args.kesit)[0]
    if len(eslesme) == 0:
        raise SystemExit(f"Kesit {args.kesit} test setinde yok. Sadece görülmemiş hastalar seçilebilir.")
    i = int(eslesme[0])
    tahmin = tahmin_et(model, G[i], cihaz) > 0.5
    gercek = M[i].astype(bool)
    dice = dice_skoru(tahmin, gercek)
    tip = TUMOR_TIPLERI[int(E[i])].lower()
    bos = np.zeros_like(M[i])
    print(f"Ana kesit {args.kesit} | hasta {P[i]} | {tip} | Dice {dice:.3f}")

    # 5) SORU — tahmin yok, sadece MR
    fig, ax = vg.tuval()
    ust_baslik(ax, "TEST  ·  GÖRÜLMEMİŞ HASTA", "Model bulabilecek mi?",
               "Bu hastanın MR'ını model eğitimde hiç görmedi")
    vg.mr_ciz(ax, G[i], bos, BX, BY, BUYUK, r=26, kontur=False, dolgu=0)
    kartlar(ax, 1440, [
        ("Bu hasta", "Eğitimde yok", "model ilk kez görüyor"),
        ("Test seti", f"{n_hasta} hasta", f"{len(G)} MR kesiti"),
    ])
    vg.dipnot(ax, "Veri: Figshare Brain Tumor Dataset · Cheng ve ark. · CC BY 4.0 · anonimleştirilmiş")
    vg.kaydet(fig, ax, cikti / "5_soru.png")

    # 6) SONUÇ — modelin tahmini
    fig, ax = vg.tuval()
    ust_baslik(ax, "SONUÇ", "İşte sonuç!", "Kırmızı alan: modelin bulduğu tümör")
    vg.mr_ciz(ax, G[i], tahmin, BX, BY, BUYUK, r=26, dolgu=0.38)
    kartlar(ax, 1440, [
        ("Bu hasta", f"Dice {dice:.2f}", "uzman çizimiyle örtüşme"),
        (f"Test · {n_hasta} yeni hasta", f"Dice {test['dice']:.2f}" if test else "—", "ortalama"),
    ])
    vg.dipnot(ax, "Dice: modelin işaretlediği alan ile uzmanın çizdiği alanın örtüşmesi (1.00 = birebir)")
    vg.kaydet(fig, ax, cikti / "6_sonuc.png")

    # 7) KARŞILAŞTIRMA — model + uzman
    fig, ax = vg.tuval()
    ust_baslik(ax, "SONUÇ  ·  KARŞILAŞTIRMA", "Uzmanla aynı yer",
               "Kırmızı: model  ·  Mavi çizgi: uzmanın çizimi")
    vg.mr_ciz(ax, G[i], tahmin, BX, BY, BUYUK, r=26, dolgu=0.38)
    uzman_cizgisi(ax, gercek, BX, BY, BUYUK)
    kartlar(ax, 1440, [
        ("Örtüşme", f"Dice {dice:.2f}", "1.00 = birebir aynı"),
        ("Tümör tipi", tip.capitalize(), "uzman etiketi"),
    ])
    vg.dipnot(ax, "Model bu hastanın uzman çizimini hiç görmedi; çizim sadece karşılaştırma için")
    vg.kaydet(fig, ax, cikti / "7_karsilastirma.png")

    # 8) DİĞER HASTALAR — tahmin.py ile aynı rastgele seçim (her biri farklı hastadan)
    rng = np.random.default_rng(args.tohum)
    hastalar = rng.permutation(np.unique(P))[:6]
    secilenler = [int(rng.choice(np.where(P == h)[0])) for h in hastalar]

    fig, ax = vg.tuval()
    ust_baslik(ax, "SONUÇ  ·  6 YENİ HASTA", "Başka hastalarda da",
               "Kırmızı: model  ·  Mavi çizgi: uzmanın çizimi")
    hucre, ara = 440, 24
    x_bas = (W - 2 * hucre - ara) / 2
    diceler = []
    for n, j in enumerate(secilenler):
        r, c = divmod(n, 2)
        x0, y0 = x_bas + c * (hucre + ara), BY + r * (hucre + ara)
        t = tahmin_et(model, G[j], cihaz) > 0.5
        dj = dice_skoru(t, M[j].astype(bool))
        diceler.append(dj)
        vg.mr_ciz(ax, G[j], t, x0, y0, hucre, dolgu=0.35)
        uzman_cizgisi(ax, M[j], x0, y0, hucre)
        cip(ax, x0 + 10, y0 + hucre - 50, TUMOR_TIPLERI[int(E[j])].lower())
        cip(ax, x0 + hucre - 10, y0 + 10, f"Dice {dj:.2f}", agirlik="bold", sag=True)
        print(f"  Hasta {P[j]:>10s} | kesit {K[j]:4d} | Dice {dj:.3f}")
    ort = f"Ortalama: {n_hasta} görülmemiş hastada Dice {test['dice']:.2f}" if test else ""
    vg.dipnot(ax, f"Kesitler rastgele seçildi · {ort}")
    vg.kaydet(fig, ax, cikti / "8_diger_hastalar.png")


if __name__ == "__main__":
    main()
