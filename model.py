"""
U-Net mimarisi (Ronneberger ve ark., 2015 — "U-Net: Convolutional Networks for
Biomedical Image Segmentation").

Fikir:
  - Sol taraf (KODLAYICI / encoder): görüntüyü adım adım küçültür, "ne var?" sorusunu öğrenir.
  - Sağ taraf (ÇÖZÜCÜ / decoder): görüntüyü adım adım büyütür, "nerede?" sorusunu cevaplar.
  - Atlama bağlantıları (skip connections): sol taraftaki ince detayları sağ tarafa taşır,
    böylece tümörün sınırları keskin çıkar.
  Çıktı: Her piksel için "bu piksel tümör mü?" olasılığı (0-1).

    Giriş 256x256 ──► 32 ─────────────────────────────► 32 ──► Çıkış 256x256
                       │                                 ▲
                       ▼ 128x128                         │
                       64 ───────────────────────► 64
                        │                           ▲
                        ▼ 64x64                     │
                        128 ───────────────► 128
                          │                   ▲
                          ▼ 32x32             │
                          256 ─────────► 256
                            │             ▲
                            ▼ 16x16       │
                            512 (darboğaz)
"""
import torch
import torch.nn as nn


class CiftKonv(nn.Module):
    """(3x3 Konvolüsyon → BatchNorm → ReLU) x 2 : U-Net'in temel yapı taşı."""

    def __init__(self, giris: int, cikis: int):
        super().__init__()
        self.blok = nn.Sequential(
            nn.Conv2d(giris, cikis, 3, padding=1, bias=False),
            nn.BatchNorm2d(cikis),
            nn.ReLU(inplace=True),
            nn.Conv2d(cikis, cikis, 3, padding=1, bias=False),
            nn.BatchNorm2d(cikis),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.blok(x)


class UNet(nn.Module):
    def __init__(self, giris_kanal: int = 1, cikis_kanal: int = 1, taban: int = 32):
        super().__init__()
        k = [taban, taban * 2, taban * 4, taban * 8, taban * 16]  # 32, 64, 128, 256, 512

        # Kodlayıcı (aşağı iniş)
        self.enc1 = CiftKonv(giris_kanal, k[0])
        self.enc2 = CiftKonv(k[0], k[1])
        self.enc3 = CiftKonv(k[1], k[2])
        self.enc4 = CiftKonv(k[2], k[3])
        self.havuz = nn.MaxPool2d(2)

        # Darboğaz
        self.darbogaz = CiftKonv(k[3], k[4])

        # Çözücü (yukarı çıkış)
        self.up4 = nn.ConvTranspose2d(k[4], k[3], 2, stride=2)
        self.dec4 = CiftKonv(k[4], k[3])
        self.up3 = nn.ConvTranspose2d(k[3], k[2], 2, stride=2)
        self.dec3 = CiftKonv(k[3], k[2])
        self.up2 = nn.ConvTranspose2d(k[2], k[1], 2, stride=2)
        self.dec2 = CiftKonv(k[2], k[1])
        self.up1 = nn.ConvTranspose2d(k[1], k[0], 2, stride=2)
        self.dec1 = CiftKonv(k[1], k[0])

        self.son = nn.Conv2d(k[0], cikis_kanal, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.havuz(e1))
        e3 = self.enc3(self.havuz(e2))
        e4 = self.enc4(self.havuz(e3))
        b = self.darbogaz(self.havuz(e4))

        # Her adımda büyüt ve kodlayıcıdaki aynı seviyeyle birleştir (skip connection)
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.son(d1)  # logit; olasılık için sigmoid uygulanır


if __name__ == "__main__":
    model = UNet()
    x = torch.randn(2, 1, 256, 256)
    print("Çıkış boyutu:", tuple(model(x).shape))
    print(f"Parametre sayısı: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} milyon")
