# Beyin MR'ında tümör tespiti (U-Net)

Beyin MR görüntüsünde tümörün yerini işaretleyen bir U-Net modeli. PyTorch ile sıfırdan eğittim, sonra eğitimde hiç kullanmadığım 36 hastada test ettim.

Öğrenme amaçlı bir proje, tıbbi teşhis için kullanılamaz.

## Sonuçlar

486 test kesitinin ortalaması:

| Ölçü | Değer |
|---|---|
| Dice | 0.761 |
| IoU | 0.668 |
| Kesinlik | 0.815 |
| Duyarlılık | 0.778 |

Tümör tipine göre Dice: meningiom 0.896, hipofiz 0.851, gliom 0.619. Model en çok gliomlarda zorlanıyor.

![Eğitim grafikleri](gorseller/egitim_grafikleri.png)

## Nasıl yaptım

- Veriyi kesitlere göre değil hastalara göre böldüm (163 eğitim, 34 doğrulama, 36 test). Yoksa aynı hastanın kesitleri hem eğitimde hem testte olurdu.
- Görüntüleri 256x256 yaptım; döndürme, kaydırma ve aynalama ile çoğalttım.
- Tümör görüntünün çok küçük bir kısmı olduğu için BCE ile Dice kaybını birlikte kullandım.
- 40 epoch eğittim (AdamW), doğrulamada en iyi çıkan modeli aldım (38. epoch).

Tüm adımlar ve grafikler `BeyinTumoru_UNet_Colab.ipynb` içinde. `egit.py` ile ayrı bir eğitim daha yaptım, onda Dice 0.751 çıktı. `ciktilar/` klasörü o eğitime ait.

## Veri

[Brain Tumor Dataset, Jun Cheng (Figshare)](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427): 233 hasta, 3064 MR kesiti.

Lisansını netleştiremediğim için MR görüntülerini buraya koymadım. Not defterini çalıştırınca görseller yeniden oluşuyor.

Cheng J. ve ark., "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition", PLoS ONE 10(10): e0140381, 2015.

## Çalıştırma

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python veri_indir.py      # yaklaşık 880 MB
python veri_hazirla.py
python egit.py
python tahmin.py
```

## Eksikler

- 486 kesitin 33'ünde tümörü neredeyse hiç bulamadı.
- Verideki her kesitte tümör var, yani sağlıklı bir görüntüde ne yapacağını bilmiyorum.
- Tek veri setinde denendi.
