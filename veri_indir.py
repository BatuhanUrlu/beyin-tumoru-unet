"""
ADIM 1 — Veri setini indir.

Kullanılan veri seti:
  "Brain Tumor Dataset" — Jun Cheng ve ark. (Southern Medical University, Çin)
  https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
  - 233 hastadan 3064 adet T1 ağırlıklı, kontrastlı beyin MR kesiti
  - Her kesitte tümör sınırı uzmanlar tarafından çizilmiş (maske)
  - 3 tümör tipi: meningiom, gliom, hipofiz (pituiter) tümörü
  - Görüntüler anonimleştirilmiştir; hasta kimliği yerine sadece numara (PID) vardır
  - Lisans: CC BY 4.0 — kullanırken makaleye atıf yapın:
      Cheng J. et al., "Enhanced Performance of Brain Tumor Classification via
      Tumor Region Augmentation and Partition", PLoS ONE 10(10), 2015.

Kullanım:
  python veri_indir.py            # veri/ham klasörüne indirir ve açar (~880 MB)
"""
import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için

DOSYALAR = [
    # (dosya adı, figshare indirme linki, md5)
    ("brainTumorDataPublic_1-766.zip", "https://ndownloader.figshare.com/files/3381290", "74b949ad33f042e6e103523091cd1428"),
    ("brainTumorDataPublic_767-1532.zip", "https://ndownloader.figshare.com/files/3381296", "7e8a875500d2c8a346f270538e29890e"),
    ("brainTumorDataPublic_1533-2298.zip", "https://ndownloader.figshare.com/files/3381293", "8227bf6080cb71f15a88be8d25c79ae7"),
    ("brainTumorDataPublic_2299-3064.zip", "https://ndownloader.figshare.com/files/3381302", "b378a80d6174e5317d59eb28430c6652"),
    ("README.txt", "https://ndownloader.figshare.com/files/51340418", "4188f7c30957e9673c3611613071bd6e"),
]


def md5_hesapla(yol: Path) -> str:
    h = hashlib.md5()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def indir(url: str, hedef: Path) -> None:
    gecici = hedef.with_suffix(hedef.suffix + ".part")
    istek = urllib.request.Request(url, headers={"User-Agent": "beyin-tumoru-unet/1.0"})
    with urllib.request.urlopen(istek) as yanit, open(gecici, "wb") as f:
        toplam = int(yanit.headers.get("Content-Length", 0))
        inen = 0
        while True:
            parca = yanit.read(1 << 20)
            if not parca:
                break
            f.write(parca)
            inen += len(parca)
            if toplam:
                yuzde = 100 * inen / toplam
                print(f"\r  {hedef.name}: {inen / 1e6:6.1f} / {toplam / 1e6:.1f} MB ({yuzde:5.1f}%)", end="", flush=True)
    print()
    gecici.replace(hedef)


def main() -> None:
    p = argparse.ArgumentParser(description="Beyin tümörü MR veri setini indirir.")
    p.add_argument("--hedef", default="veri/ham", help="İndirme klasörü (varsayılan: veri/ham)")
    args = p.parse_args()

    hedef_klasor = Path(args.hedef)
    zip_klasor = hedef_klasor / "zip"
    mat_klasor = hedef_klasor / "mat"
    zip_klasor.mkdir(parents=True, exist_ok=True)
    mat_klasor.mkdir(parents=True, exist_ok=True)

    for ad, url, md5 in DOSYALAR:
        yol = zip_klasor / ad
        if yol.exists() and md5_hesapla(yol) == md5:
            print(f"  {ad}: zaten indirilmiş, atlanıyor.")
            continue
        print(f"İndiriliyor: {ad}")
        indir(url, yol)
        if md5_hesapla(yol) != md5:
            sys.exit(f"HATA: {ad} dosyasının MD5 özeti tutmuyor. Dosya bozuk inmiş olabilir, tekrar deneyin.")

    print("Zip dosyaları açılıyor...")
    for ad, _, _ in DOSYALAR:
        if not ad.endswith(".zip"):
            continue
        with zipfile.ZipFile(zip_klasor / ad) as z:
            for uye in z.infolist():
                if uye.filename.lower().endswith(".mat"):
                    # Klasör yapısını yok say, tüm .mat dosyalarını tek klasöre çıkar
                    hedef_dosya = mat_klasor / Path(uye.filename).name
                    if not hedef_dosya.exists():
                        with z.open(uye) as kaynak, open(hedef_dosya, "wb") as f:
                            f.write(kaynak.read())

    adet = len(list(mat_klasor.glob("*.mat")))
    print(f"Tamam! {adet} adet MR kesiti '{mat_klasor}' klasöründe.")


if __name__ == "__main__":
    main()
