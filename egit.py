"""
ADIM 3 — U-Net modelini eğit.

  - Kayıp fonksiyonu: BCE + Dice  (Dice, tümör gibi küçük bölgelerde dengesizliği giderir)
  - Her epoch sonunda doğrulama setinde Dice skoru ölçülür, en iyi model kaydedilir
  - Eğitim bitince model, HİÇ GÖRMEDİĞİ test hastalarında değerlendirilir

Kullanım:
  python egit.py                 # varsayılan: 40 epoch
  python egit.py --epoch 10      # hızlı deneme

Çıktılar (ciktilar/ klasörü):
  en_iyi_model.pt      eğitilmiş model ağırlıkları
  egitim_gunlugu.csv   her epoch'un kayıp ve Dice değerleri
  egitim_grafigi.png   eğitim eğrileri
  test_sonucu.txt      görülmemiş hastalardaki başarı
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import UNet
from veri_seti import BeyinMRVeriSeti

sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için


def tohum_ayarla(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)


def dice_kaybi(logit, hedef, eps=1.0):
    olasilik = torch.sigmoid(logit)
    kesisim = (olasilik * hedef).sum(dim=(1, 2, 3))
    toplam = olasilik.sum(dim=(1, 2, 3)) + hedef.sum(dim=(1, 2, 3))
    return 1 - ((2 * kesisim + eps) / (toplam + eps)).mean()


def kayip_hesapla(logit, hedef):
    return F.binary_cross_entropy_with_logits(logit, hedef) + dice_kaybi(logit, hedef)


def metrikler(logit, hedef):
    """Her görüntü için Dice ve IoU (0 = hiç tutmadı, 1 = birebir aynı)."""
    tahmin = (torch.sigmoid(logit) > 0.5).float()
    kesisim = (tahmin * hedef).sum(dim=(1, 2, 3))
    toplam = tahmin.sum(dim=(1, 2, 3)) + hedef.sum(dim=(1, 2, 3))
    dice = (2 * kesisim + 1e-6) / (toplam + 1e-6)
    iou = (kesisim + 1e-6) / (toplam - kesisim + 1e-6)
    return dice, iou


@torch.no_grad()
def degerlendir(model, yukleyici, cihaz, amp):
    model.eval()
    toplam_kayip, diceler, iouler = 0.0, [], []
    for x, y in yukleyici:
        x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
        with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=amp):
            logit = model(x)
        logit = logit.float()
        toplam_kayip += kayip_hesapla(logit, y).item() * len(x)
        d, i = metrikler(logit, y)
        diceler.append(d.cpu())
        iouler.append(i.cpu())
    diceler, iouler = torch.cat(diceler), torch.cat(iouler)
    return toplam_kayip / len(diceler), diceler.mean().item(), iouler.mean().item()


def grafik_ciz(gunluk, yol):
    epochlar = [g["epoch"] for g in gunluk]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(epochlar, [g["egitim_kayip"] for g in gunluk], label="Eğitim")
    a1.plot(epochlar, [g["dogrulama_kayip"] for g in gunluk], label="Doğrulama")
    a1.set_title("Kayıp (düşük = iyi)")
    a1.set_xlabel("Epoch")
    a1.legend()
    a2.plot(epochlar, [g["egitim_dice"] for g in gunluk], label="Eğitim")
    a2.plot(epochlar, [g["dogrulama_dice"] for g in gunluk], label="Doğrulama")
    a2.set_title("Dice skoru (yüksek = iyi)")
    a2.set_xlabel("Epoch")
    a2.set_ylim(0, 1)
    a2.legend()
    fig.tight_layout()
    fig.savefig(yol, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="U-Net ile beyin tümörü segmentasyonu eğitimi.")
    p.add_argument("--veri", default="veri/islenmis")
    p.add_argument("--cikti", default="ciktilar")
    p.add_argument("--epoch", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--isci", type=int, default=0,
                   help="Veri yükleme işçi sayısı. 0 = ana işlemde yükle (Windows'ta en sorunsuz seçenek)")
    p.add_argument("--tohum", type=int, default=42)
    args = p.parse_args()

    tohum_ayarla(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cihaz.type == "cuda"  # Ekran kartında karışık hassasiyet (bfloat16) ile hızlandır
    print(f"Cihaz: {torch.cuda.get_device_name(0) if amp else 'CPU (yavaş olacak)'}")

    veri = Path(args.veri)
    egitim = BeyinMRVeriSeti(veri / "egitim.npz", artirma=True)
    dogrulama = BeyinMRVeriSeti(veri / "dogrulama.npz")
    test = BeyinMRVeriSeti(veri / "test.npz")
    print(f"Eğitim: {len(egitim)} kesit | Doğrulama: {len(dogrulama)} | Test: {len(test)}")

    ortak = dict(num_workers=args.isci, pin_memory=amp, persistent_workers=args.isci > 0)
    egitim_yukleyici = DataLoader(egitim, batch_size=args.batch, shuffle=True, drop_last=True, **ortak)
    dogrulama_yukleyici = DataLoader(dogrulama, batch_size=args.batch * 2, **ortak)

    model = UNet().to(cihaz)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epoch)

    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    model_yolu = cikti / "en_iyi_model.pt"
    en_iyi_dice, gunluk = -1.0, []

    for epoch in range(1, args.epoch + 1):
        model.train()
        baslangic = time.time()
        toplam_kayip, diceler = 0.0, []
        for x, y in egitim_yukleyici:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            with torch.autocast(cihaz.type, dtype=torch.bfloat16, enabled=amp):
                logit = model(x)
            logit = logit.float()
            kayip = kayip_hesapla(logit, y)

            optimizer.zero_grad(set_to_none=True)
            kayip.backward()
            optimizer.step()

            toplam_kayip += kayip.item() * len(x)
            diceler.append(metrikler(logit.detach(), y)[0].cpu())
        zamanlayici.step()

        egitim_kayip = toplam_kayip / (len(egitim_yukleyici) * args.batch)
        egitim_dice = torch.cat(diceler).mean().item()
        dogr_kayip, dogr_dice, dogr_iou = degerlendir(model, dogrulama_yukleyici, cihaz, amp)

        isaret = ""
        if dogr_dice > en_iyi_dice:
            en_iyi_dice = dogr_dice
            torch.save({"model": model.state_dict(), "epoch": epoch, "dogrulama_dice": dogr_dice}, model_yolu)
            isaret = "  ← en iyi, kaydedildi"
        print(
            f"Epoch {epoch:3d}/{args.epoch} | {time.time() - baslangic:5.1f} sn | "
            f"eğitim kayıp {egitim_kayip:.4f} dice {egitim_dice:.3f} | "
            f"doğrulama kayıp {dogr_kayip:.4f} dice {dogr_dice:.3f} iou {dogr_iou:.3f}{isaret}",
            flush=True,
        )
        gunluk.append(dict(epoch=epoch, egitim_kayip=egitim_kayip, egitim_dice=egitim_dice,
                           dogrulama_kayip=dogr_kayip, dogrulama_dice=dogr_dice, dogrulama_iou=dogr_iou))

    with open(cikti / "egitim_gunlugu.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=gunluk[0].keys())
        yazici.writeheader()
        yazici.writerows(gunluk)
    grafik_ciz(gunluk, cikti / "egitim_grafigi.png")

    # --- Görülmemiş hastalarda final değerlendirme ---
    kayit = torch.load(model_yolu, map_location=cihaz, weights_only=True)
    model.load_state_dict(kayit["model"])
    test_yukleyici = DataLoader(test, batch_size=args.batch * 2)
    _, test_dice, test_iou = degerlendir(model, test_yukleyici, cihaz, amp)
    hasta_sayisi = len(set(test.pidler.tolist()))
    sonuc = (
        f"En iyi model: epoch {kayit['epoch']} (doğrulama Dice {kayit['dogrulama_dice']:.3f})\n"
        f"TEST ({hasta_sayisi} görülmemiş hasta, {len(test)} kesit): Dice {test_dice:.3f} | IoU {test_iou:.3f}\n"
    )
    (cikti / "test_sonucu.txt").write_text(sonuc, encoding="utf-8")
    print("\n" + sonuc)


if __name__ == "__main__":
    main()
