# Beyin MR'ında tümör segmentasyonu (U-Net)

Beyin MR kesitlerinde tümör bölgesini piksel piksel işaretleyen bir U-Net modeli. Modeli PyTorch ile sıfırdan eğittim ve eğitimde hiç kullanılmayan hastalarda test ettim.

**Uyarı:** Bu proje eğitim amaçlıdır. Tıbbi teşhis, tedavi veya klinik karar için kullanılamaz.

## Veri

[Brain Tumor Dataset, Jun Cheng (Figshare)](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427): 233 hastadan 3064 adet T1 ağırlıklı, kontrastlı MR kesiti ve tümör maskeleri. Tümör tipleri: meningiom (708 kesit), gliom (1426), hipofiz tümörü (930). Görüntülerde hasta adı yok, yalnızca veri setinin kendi hasta numaraları var.

Lisans: Proje dosyalarında CC BY 4.0 olarak yazıyor. Ancak Aralık 2026'da Figshare API kaydında lisans alanı boş görünüyordu, bu yüzden MR kesitlerini bu depoya koymadım. Not defterini çalıştırınca görseller yeniden oluşur. Veriyi kullanmadan önce lisansı kaynak sayfadan kontrol edin.

Atıf: Cheng J. ve ark., "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition", PLoS ONE 10(10): e0140381, 2015.

Ham veri bu depoda yok, `veri_indir.py` ile indirilir (yaklaşık 880 MB).

## Yöntem

- **Hasta bazlı bölme:** Hastaların %70'i eğitim, %15'i doğrulama, kalanı test. Aynı hastanın kesitleri iki gruba birden düşmez.

| Bölüm | Hasta | Kesit |
|---|---|---|
| Eğitim | 163 | 2179 |
| Doğrulama | 34 | 399 |
| Test | 36 | 486 |

- **Ön işleme:** Uç parlaklık değerleri kırpılır, görüntüler 256x256'ya küçültülür.
- **Veri artırma:** Yatay aynalama, döndürme, kaydırma, ölçekleme, parlaklık ve kontrast değişimi.
- **Model:** 4 seviyeli U-Net, yaklaşık 7,76 milyon parametre.
- **Eğitim:** BCE + Dice kaybı, AdamW, cosine öğrenme oranı, 40 epoch. Doğrulama Dice'ı en yüksek olan model saklanır.

## Sonuçlar

Aşağıdaki sayılar `BeyinTumoru_UNet_Colab.ipynb` içindeki kayıtlı çıktılardan. Değerler 486 test kesitinin ortalaması, en iyi model 38. epoch.

| Ölçü | Test |
|---|---|
| Dice | 0.761 |
| IoU | 0.668 |
| Kesinlik | 0.815 |
| Duyarlılık | 0.778 |

Tümör tipine göre:

| Tip | Kesit | Dice |
|---|---|---|
| Meningiom | 129 | 0.896 |
| Gliom | 214 | 0.619 |
| Hipofiz tümörü | 143 | 0.851 |

![Eğitim grafikleri](gorseller/egitim_grafikleri.png)

**İkinci eğitim:** Aynı veri bölmesiyle `egit.py` betiğini ayrıca çalıştırdım. Bu ayrı eğitimde test Dice 0.751, IoU 0.651 çıktı (en iyi model 29. epoch). `ciktilar/` klasöründeki dosyalar bu eğitime ait, yukarıdaki tabloya değil.

Not defteri Colab'da çalışacak şekilde yazıldı, ama kayıtlı çıktılar kendi bilgisayarımdaki RTX 4060 Laptop ekran kartından. 40 epoch orada 17,4 dakika sürdü.

## Çalıştırma

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python veri_indir.py      # veriyi indirir
python veri_hazirla.py    # işler ve hasta bazlı böler
python egit.py            # eğitir
python tahmin.py          # test hastalarında tahmin görselleri üretir
```

Tek bir görüntü denemek için: `python tahmin.py --goruntu ornek.jpg`

Eğitilmiş model dosyası (yaklaşık 31 MB) depoda yok, tahminden önce `egit.py` çalıştırılmalı.

Colab için: not defterini yükleyin, çalışma zamanı türünü GPU yapın ve tüm hücreleri çalıştırın.

## Dosyalar

| Dosya | Görev |
|---|---|
| `BeyinTumoru_UNet_Colab.ipynb` | Bütün adımlar ve ayrıntılı test analizi |
| `veri_indir.py`, `veri_hazirla.py`, `veri_seti.py` | Veri indirme, işleme, yükleme |
| `model.py` | U-Net |
| `egit.py`, `tahmin.py` | Eğitim ve tahmin |
| `video_gorselleri.py`, `sonuc_gorselleri.py` | Tanıtım videosu için dikey görseller (isteğe bağlı) |
| `gorseller/` | Not defterinin çıktılarından alınan görseller |
| `ciktilar/` | `egit.py` ile yapılan ikinci eğitimin kayıtları |

## Sınırlılıklar

- Gliomlarda başarı belirgin şekilde düşük (Dice 0.619).
- 486 test kesitinin 33'ünde model tümörü neredeyse hiç bulamadı (Dice < 0.1).
- Veri setindeki her kesitte tümör var. Model sağlıklı kesitlerde test edilmedi, yani yanlış alarm oranı bilinmiyor.
- Tek veri seti ve tek bir hasta bölmesi kullanıldı. Başka hastane, cihaz veya MR türünde nasıl davranacağı ölçülmedi.
- Kesitler tek tek işleniyor, komşu kesitlerdeki 3B bilgi kullanılmıyor.
