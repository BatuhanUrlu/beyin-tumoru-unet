"""
ADIM 4 — Model daha önce HİÇ GÖRMEDİĞİ hastaların MR'ında tümörü bulabilecek mi?

İki kullanım şekli:
  1) Test setindeki (eğitimde hiç kullanılmamış) hastalar üzerinde:
       python tahmin.py                  # 6 farklı hastadan örnek
       python tahmin.py --adet 10
  2) Kendi MR görüntün (PNG/JPG) üzerinde:
       python tahmin.py --goruntu ornek_mr.jpg

Çıktılar ciktilar/tahminler/ klasörüne kaydedilir:
  - test_ornekleri.png : MR | Uzman çizimi | Model tahmini | Karşılaştırma
  - hasta_*.png        : Videoya koymalık tek görsel (tümör kırmızıyla işaretli)

UYARI: Bu bir eğitim/hobi projesidir. Tıbbi teşhis için KULLANILAMAZ.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from model import UNet

sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için

TUMOR_TIPLERI = {1: "Meningiom", 2: "Gliom", 3: "Hipofiz tümörü"}
KIRMIZI = (1.0, 0.15, 0.15)
YESIL = (0.2, 1.0, 0.3)


def model_yukle(yol: str, cihaz):
    model = UNet().to(cihaz)
    kayit = torch.load(yol, map_location=cihaz, weights_only=True)
    model.load_state_dict(kayit["model"])
    model.eval()
    return model


@torch.no_grad()
def tahmin_et(model, goruntu_uint8: np.ndarray, cihaz) -> np.ndarray:
    """256x256 uint8 görüntü → 256x256 olasılık haritası (0-1)."""
    x = torch.from_numpy(goruntu_uint8).float().div(255).unsqueeze(0).unsqueeze(0).to(cihaz)
    return torch.sigmoid(model(x))[0, 0].cpu().numpy()


def dice_skoru(tahmin: np.ndarray, gercek: np.ndarray) -> float:
    kesisim = (tahmin & gercek).sum()
    return (2 * kesisim + 1e-6) / (tahmin.sum() + gercek.sum() + 1e-6)


def renkli_katman(maske: np.ndarray, renk, alfa=0.45) -> np.ndarray:
    katman = np.zeros((*maske.shape, 4))
    katman[maske > 0] = (*renk, alfa)
    return katman


def isaretle(ax, goruntu, maske, renk=KIRMIZI, alfa=0.45, cerceve=True):
    ax.imshow(goruntu, cmap="gray")
    if maske.any():
        ax.imshow(renkli_katman(maske, renk, alfa))
        if cerceve:
            ax.contour(maske, levels=[0.5], colors=[renk], linewidths=1.8)
    ax.axis("off")


def video_gorseli(goruntu, tahmin_maske, baslik, yol):
    """Siyah arka planlı, tümörü kırmızıyla işaretleyen tek görsel."""
    fig, ax = plt.subplots(figsize=(6, 6.6), facecolor="black")
    isaretle(ax, goruntu, tahmin_maske)
    ax.set_title(baslik, color="white", fontsize=14, pad=12)
    fig.tight_layout()
    fig.savefig(yol, dpi=150, facecolor="black")
    plt.close(fig)


def test_setinde_tahmin(model, cihaz, args, cikti: Path):
    veri = np.load(args.veri)
    goruntuler, maskeler = veri["goruntuler"], veri["maskeler"]
    etiketler, pidler, kimlikler = veri["etiketler"], veri["pidler"], veri["kimlikler"]

    # Her biri FARKLI hastadan olacak şekilde rastgele kesitler seç
    rng = np.random.default_rng(args.tohum)
    hastalar = rng.permutation(np.unique(pidler))[: args.adet]
    secilenler = [rng.choice(np.where(pidler == h)[0]) for h in hastalar]

    fig, eksenler = plt.subplots(len(secilenler), 4, figsize=(13, 3.3 * len(secilenler)))
    eksenler = np.atleast_2d(eksenler)
    for satir, i in zip(eksenler, secilenler):
        olasilik = tahmin_et(model, goruntuler[i], cihaz)
        tahmin_maske = olasilik > 0.5
        gercek = maskeler[i].astype(bool)
        dice = dice_skoru(tahmin_maske, gercek)
        tip = TUMOR_TIPLERI[int(etiketler[i])]

        satir[0].imshow(goruntuler[i], cmap="gray")
        satir[0].axis("off")
        satir[0].set_title(f"MR — hasta {pidler[i]}\n({tip})")
        isaretle(satir[1], goruntuler[i], gercek, YESIL)
        satir[1].set_title("Uzman çizimi (gerçek)")
        isaretle(satir[2], goruntuler[i], tahmin_maske, KIRMIZI)
        satir[2].set_title("Model tahmini")
        satir[3].imshow(goruntuler[i], cmap="gray")
        satir[3].imshow(renkli_katman(tahmin_maske, KIRMIZI, 0.4))
        satir[3].contour(gercek, levels=[0.5], colors=[YESIL], linewidths=1.5)
        satir[3].axis("off")
        satir[3].set_title(f"Karşılaştırma — Dice {dice:.2f}")

        video_gorseli(
            goruntuler[i], tahmin_maske,
            f"Görülmemiş hasta #{pidler[i]} — modelin bulduğu tümör",
            cikti / f"hasta_{pidler[i]}_kesit_{kimlikler[i]}.png",
        )
        print(f"  Hasta {pidler[i]:>8s} | kesit {kimlikler[i]:4d} | {tip:15s} | Dice {dice:.3f}")

    fig.suptitle("Yeşil çizgi: uzman çizimi   •   Kırmızı alan: modelin tahmini", fontsize=12)
    fig.tight_layout()
    fig.savefig(cikti / "test_ornekleri.png", dpi=120)
    plt.close(fig)


def dis_goruntude_tahmin(model, cihaz, args, cikti: Path):
    g = np.array(Image.open(args.goruntu).convert("L"), dtype=np.float32)
    alt, ust = np.percentile(g, (0.5, 99.5))
    g = ((np.clip(g, alt, ust) - alt) / max(ust - alt, 1e-6) * 255).astype(np.uint8)
    g = np.array(Image.fromarray(g).resize((256, 256), Image.BILINEAR))
    tahmin_maske = tahmin_et(model, g, cihaz) > 0.5
    yol = cikti / f"{Path(args.goruntu).stem}_tahmin.png"
    baslik = "Modelin bulduğu tümör" if tahmin_maske.any() else "Model tümör bulamadı"
    video_gorseli(g, tahmin_maske, baslik, yol)
    print(f"  Kaydedildi: {yol}")
    print("  Not: Model T1 kontrastlı MR kesitleriyle eğitildi; farklı türde görüntülerde yanılabilir.")


def main() -> None:
    p = argparse.ArgumentParser(description="Eğitilmiş U-Net ile tümör tahmini.")
    p.add_argument("--model", default="ciktilar/en_iyi_model.pt")
    p.add_argument("--veri", default="veri/islenmis/test.npz")
    p.add_argument("--goruntu", help="Kendi MR görüntün (PNG/JPG)")
    p.add_argument("--adet", type=int, default=6)
    p.add_argument("--tohum", type=int, default=7)
    p.add_argument("--cikti", default="ciktilar/tahminler")
    args = p.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_yukle(args.model, cihaz)
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    if args.goruntu:
        dis_goruntude_tahmin(model, cihaz, args, cikti)
    else:
        test_setinde_tahmin(model, cihaz, args, cikti)
        print(f"Görseller: {cikti.resolve()}")


if __name__ == "__main__":
    main()
