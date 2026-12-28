"""
VİDEO GÖRSELLERİ — "Bir yapay zekâ modeli eğittim." cümlesi için 4 dikey görsel.

Her görsel 1080x1920 piksel (9:16; Reels / TikTok / Shorts):
  1_veri.png             Eğitim setinden MR kesitleri + uzman çizimi tümör sınırları
  2_unet_mimarisi.png    U-Net şeması (kodlayıcı, darboğaz, çözücü, atlama bağlantıları)
  3_egitim_ekrani.png    Terminal görünümünde gerçek eğitim günlüğü
  4_ogrenme_egrisi.png   Epoch'a göre doğrulama Dice skoru (öğrenme eğrisi)

Görsellerdeki bütün sayılar projenin kendi dosyalarından okunur, elle yazılmaz:
  veri/islenmis/egitim.npz      hasta / kesit sayıları, MR kesitleri ve maskeler
  model.py                      parametre sayısı (model CPU'da kurulur, GPU kullanılmaz)
  ciktilar/egitim_log.txt       GPU adı, epoch satırları, epoch süreleri
  ciktilar/egitim_gunlugu.csv   öğrenme eğrisi (yoksa egitim_log.txt kullanılır)
  ciktilar/test_sonucu.txt      en iyi epoch ve test Dice'ı

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe video_gorselleri.py               # dördü birden
  .venv\\Scripts\\python.exe video_gorselleri.py --sadece 1 2  # sadece seçilenler
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler için

# ----------------------------------------------------------------------------------------
# Ortak stil: tuval, renkler, yazı tipleri
# ----------------------------------------------------------------------------------------
W, H, DPI = 1080, 1920, 100  # 10.8 x 19.2 inç x 100 dpi = 1080 x 1920 piksel

ARKA = "#0B111A"        # arka plan (koyu lacivert-siyah)
PANEL = "#111A26"       # kart / pencere yüzeyi
KENAR = "#1E2A38"       # ince çerçeve ve ızgara çizgileri
METIN = "#F2F5F9"       # ana yazı
SOLUK = "#93A1B3"       # ikincil yazı
SONUK = "#56647A"       # üçüncül yazı, pasif öğeler
CAMGOBEGI = "#1AB0CF"   # tek soğuk vurgu rengi (çizgi, ok, çubuk)
CAMGOBEGI_ACIK = "#7FDDF0"  # aynı tonun açığı (koyu zemin üstünde küçük yazılar için)
TUMOR = "#F2553A"       # tümör vurgusu (kırmızı-turuncu)

KENAR_BOSLUGU = 60      # sol / sağ kenar boşluğu (piksel)

FONT_KLASORU = Path("C:/Windows/Fonts")
FONT_DOSYALARI = {
    "regular": "segoeui.ttf",
    "semibold": "seguisb.ttf",
    "bold": "segoeuib.ttf",
    "black": "seguibl.ttf",
    "mono": "consola.ttf",
    "mono_bold": "consolab.ttf",
}
TUMOR_TIPLERI = {1: "meningiom", 2: "gliom", 3: "hipofiz"}

# Görsel 1 için elle seçilmiş eğitim kesitleri (dosya kimliği): 3 tümör tipi x 3 kesit düzlemi
# (aksiyel / koronal / sagital), her biri farklı bir hastadan.
SECILI_KESITLER = [
    21, 2879, 1078, 2697,
    628, 972, 2111, 399,
    1731, 2405, 4, 1374,
    2378, 507, 1608, 2959,
    306, 2051, 1183, 116,
]
ORNEK_KESIT = 4  # Görsel 2'de giriş / çıkış olarak gösterilen kesit (büyük, net bir meningiom)


def px(boyut_piksel: float) -> float:
    """Piksel cinsinden yazı boyutunu matplotlib'in punto birimine çevirir."""
    return boyut_piksel * 72 / DPI


def font(agirlik: str, boyut_piksel: float) -> FontProperties:
    yol = FONT_KLASORU / FONT_DOSYALARI[agirlik]
    if yol.exists():
        return FontProperties(fname=str(yol), size=px(boyut_piksel))
    # Windows dışı sistemlerde matplotlib'in kendi fontuna düş
    aile = "DejaVu Sans Mono" if agirlik.startswith("mono") else "DejaVu Sans"
    kalinlik = "bold" if agirlik in ("bold", "black", "mono_bold", "semibold") else "normal"
    return FontProperties(family=aile, weight=kalinlik, size=px(boyut_piksel))


def genislik(ax, artist) -> float:
    """Çizilmiş bir yazının piksel cinsinden genişliği."""
    return artist.get_window_extent(ax.figure.canvas.get_renderer()).width


def yazi(ax, x, y, metin, boyut, agirlik="regular", renk=METIN, ha="left", va="baseline",
         maks_genislik=None, **kw):
    """Piksel koordinatlarında yazı yazar; maks_genislik verilirse taşmasın diye küçültür."""
    t = ax.text(x, y, metin, fontproperties=font(agirlik, boyut), color=renk, ha=ha, va=va, **kw)
    if maks_genislik:
        g = genislik(ax, t)
        if g > maks_genislik:
            t.set_fontproperties(font(agirlik, boyut * maks_genislik / g * 0.98))
    return t


def kutu(ax, x, y, w, h, r, renk, kenar_renk=None, lw=0, alpha=1.0, z=2):
    """Köşeleri yuvarlatılmış dikdörtgen (x, y = sol üst köşe)."""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=renk, edgecolor=kenar_renk or "none", linewidth=px(lw),
                       alpha=alpha, zorder=z)
    ax.add_patch(p)
    return p


def ok(ax, bas, son, renk, lw=4, kafa=26, z=4):
    ax.add_patch(FancyArrowPatch(bas, son, arrowstyle="-|>", mutation_scale=kafa, color=renk,
                                 linewidth=px(lw), shrinkA=0, shrinkB=0, zorder=z,
                                 joinstyle="miter", capstyle="butt"))


def tuval():
    """1080x1920 koyu tuval; tek eksen, koordinatlar piksel (0,0 = sol üst)."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.patch.set_facecolor(ARKA)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    # Hafif dikey gradyan + üstte çok soluk camgöbeği parıltı (düz siyah yerine derinlik)
    yy, xx = np.mgrid[0:H:8, 0:W:8]
    ust, alt = np.array([0x0E, 0x16, 0x22]) / 255, np.array([0x07, 0x0B, 0x11]) / 255
    t = (yy / H)[..., None]
    zemin = ust * (1 - t) + alt * t
    parilti = np.exp(-(((xx - W * 0.5) / 700) ** 2 + ((yy + 150) / 650) ** 2))[..., None]
    zemin = zemin + parilti * (np.array([0x1A, 0xB0, 0xCF]) / 255) * 0.07
    ax.imshow(np.clip(zemin, 0, 1), extent=(0, W, H, 0), zorder=0, interpolation="bilinear")
    return fig, ax


def kaydet(fig, ax, yol: Path):
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("auto")
    fig.savefig(yol, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    # Video düzenleyicilerde sorun çıkmasın diye saydamlık kanalı olmadan (RGB) kaydet
    with Image.open(yol) as im:
        rgb = im.convert("RGB")
    assert rgb.size == (W, H), f"Beklenmeyen boyut: {rgb.size}"
    rgb.save(yol, optimize=True)
    print(f"  Kaydedildi: {yol}")


def baslik_ciz(ax, adim, etiket, baslik, alt_baslik):
    """Dört görselde aynı yerleşim: üst etiket, büyük başlık, gri alt başlık."""
    x = KENAR_BOSLUGU
    kutu(ax, x, 122, 10, 40, 5, CAMGOBEGI)
    yazi(ax, x + 28, 155, f"ADIM {adim}/4  ·  {etiket}", 34, "semibold", CAMGOBEGI_ACIK)
    yazi(ax, x - 4, 258, baslik, 84, "bold", METIN, maks_genislik=W - 2 * x)
    yazi(ax, x, 326, alt_baslik, 42, "regular", SOLUK, maks_genislik=W - 2 * x)


def dipnot(ax, metin):
    yazi(ax, W / 2, 1850, metin, 26, "regular", SONUK, ha="center", maks_genislik=W - 2 * KENAR_BOSLUGU)


def mr_ciz(ax, goruntu, maske, x0, y0, boyut, r=18, sadece_maske=False, kontur=True, dolgu=0.22):
    """Kare bir alana MR kesitini çizer, tümör sınırını kırmızı-turuncu konturla işaretler."""
    zemin = kutu(ax, x0, y0, boyut, boyut, r, "#000000", z=2)
    n = goruntu.shape[0]
    if sadece_maske:
        # Model çıktısı gibi: siyah zemin, çok soluk beyin silueti, parlak tümör bölgesi
        im = ax.imshow(goruntu, cmap="gray", vmin=0, vmax=255 / 0.16,
                       extent=(x0, x0 + boyut, y0 + boyut, y0), zorder=3, interpolation="antialiased")
    else:
        im = ax.imshow(goruntu, cmap="gray", vmin=0, vmax=235,
                       extent=(x0, x0 + boyut, y0 + boyut, y0), zorder=3, interpolation="antialiased")
    im.set_clip_path(zemin)
    xs = x0 + (np.arange(n) + 0.5) * boyut / n
    ys = y0 + (np.arange(n) + 0.5) * boyut / n
    m = maske.astype(float)
    if dolgu > 0:
        cf = ax.contourf(xs, ys, m, levels=[0.5, 1.5], colors=[TUMOR], alpha=dolgu, zorder=4)
        cf.set_clip_path(zemin)
    if kontur:
        olcek = boyut / 240
        for lw, alpha in ((10 * olcek, 0.25), (3.2 * olcek, 1.0)):  # parıltı + net çizgi
            cs = ax.contour(xs, ys, m, levels=[0.5], colors=[TUMOR], linewidths=px(lw), alpha=alpha, zorder=5)
            cs.set_clip_path(zemin)
    kutu(ax, x0, y0, boyut, boyut, r, "none", kenar_renk=KENAR, lw=2, z=6)


# ----------------------------------------------------------------------------------------
# Veri okuma
# ----------------------------------------------------------------------------------------
SATIR_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s*\|\s*([\d.]+) sn \| eğitim kayıp ([\d.]+) dice ([\d.]+) \| "
    r"doğrulama kayıp ([\d.]+) dice ([\d.]+) iou ([\d.]+)(.*)"
)


def egitim_verisini_yukle(kok: Path):
    d = np.load(kok / "veri" / "islenmis" / "egitim.npz")
    return {k: d[k] for k in ("goruntuler", "maskeler", "etiketler", "pidler", "kimlikler")}


def log_oku(kok: Path):
    """ciktilar/egitim_log.txt -> GPU adı, toplam epoch ve her epoch'un değerleri."""
    metin = (kok / "ciktilar" / "egitim_log.txt").read_text(encoding="utf-8", errors="replace")
    gpu, epochlar, toplam = "?", [], None
    for satir in metin.splitlines():
        if satir.startswith("Cihaz:"):
            gpu = satir.split(":", 1)[1].strip()
        m = SATIR_RE.search(satir)
        if m:
            toplam = int(m.group(2))
            epochlar.append(dict(
                epoch=int(m.group(1)), sure=float(m.group(3)),
                egitim_kayip=float(m.group(4)), egitim_dice=float(m.group(5)),
                dogrulama_kayip=float(m.group(6)), dogrulama_dice=float(m.group(7)),
                dogrulama_iou=float(m.group(8)), en_iyi="en iyi" in m.group(9),
            ))
    return gpu, toplam, epochlar


def gunluk_oku(kok: Path):
    """Öğrenme eğrisi: varsa egitim_gunlugu.csv (tam hassasiyet), yoksa log satırları."""
    yol = kok / "ciktilar" / "egitim_gunlugu.csv"
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            return [{k: (int(float(v)) if k == "epoch" else float(v)) for k, v in s.items()}
                    for s in csv.DictReader(f)], "egitim_gunlugu.csv"
    print("  Uyarı: egitim_gunlugu.csv yok (eğitim sürüyor olabilir), egitim_log.txt kullanılıyor.")
    return log_oku(kok)[2], "egitim_log.txt"


def test_oku(kok: Path):
    yol = kok / "ciktilar" / "test_sonucu.txt"
    if not yol.exists():
        return None
    metin = yol.read_text(encoding="utf-8")
    m1 = re.search(r"epoch (\d+) \(doğrulama Dice ([\d.]+)\)", metin)
    m2 = re.search(r"TEST \((\d+) görülmemiş hasta, (\d+) kesit\): Dice ([\d.]+) \| IoU ([\d.]+)", metin)
    if not (m1 and m2):
        return None
    return dict(en_iyi_epoch=int(m1.group(1)), en_iyi_dice=float(m1.group(2)),
                hasta=int(m2.group(1)), kesit=int(m2.group(2)),
                dice=float(m2.group(3)), iou=float(m2.group(4)))


def parametre_sayisi() -> int:
    from model import UNet  # sadece CPU'da kurulur; ağırlık yüklenmez, GPU kullanılmaz
    return sum(p.numel() for p in UNet().parameters())


# ----------------------------------------------------------------------------------------
# 1) VERİ
# ----------------------------------------------------------------------------------------
def gorsel_veri(veri, yol: Path):
    g, m, e = veri["goruntuler"], veri["maskeler"], veri["etiketler"]
    kimlikler, pidler = veri["kimlikler"], veri["pidler"]
    n_hasta, n_kesit = len(set(pidler.tolist())), len(g)

    # Seçili kesitleri kimlikten bul; bulunamayan olursa aynı tipten rastgele tamamla
    konum = {int(k): i for i, k in enumerate(kimlikler)}
    secim = [konum[k] for k in SECILI_KESITLER if k in konum]
    rng = np.random.default_rng(0)
    while len(secim) < 20:
        aday = int(rng.integers(len(g)))
        if aday not in secim and m[aday].sum() > 300:
            secim.append(aday)

    fig, ax = tuval()
    baslik_ciz(ax, 1, "VERİ", f"{n_hasta} hasta · {n_kesit} MR kesiti",
               "Kırmızı çizgi: uzmanın çizdiği tümör sınırı")

    kol, bosluk, y_bas = 4, 14, 378
    hucre = (W - 2 * 46 - (kol - 1) * bosluk) / kol
    for n, i in enumerate(secim[:20]):
        r, c = divmod(n, kol)
        x0, y0 = 46 + c * (hucre + bosluk), y_bas + r * (hucre + bosluk)
        mr_ciz(ax, g[i], m[i], x0, y0, hucre)
        # Tümör tipi etiketi (karonun sol alt köşesi)
        t = yazi(ax, x0 + 22, y0 + hucre - 20, TUMOR_TIPLERI[int(e[i])], 24, "semibold", METIN, zorder=8)
        kutu(ax, x0 + 10, y0 + hucre - 50, genislik(ax, t) + 24, 40, 12, "#000000", alpha=0.62, z=7)

    # Tümör tipi dağılımı (eğitim setindeki gerçek kesit sayıları)
    y_alt = y_bas + 5 * hucre + 4 * bosluk
    sayilar = np.bincount(e, minlength=4)
    etiketler = [(TUMOR_TIPLERI[k].capitalize(), int(sayilar[k])) for k in (1, 2, 3)]
    parcalar, toplam_g = [], 0
    for ad, sayi in etiketler:  # önce genişlikleri ölç, sonra ortala
        t1 = yazi(ax, 0, -100, ad + " ", 38, "regular", SOLUK)
        t2 = yazi(ax, 0, -100, str(sayi), 38, "bold", METIN)
        parcalar.append((t1, t2, genislik(ax, t1), genislik(ax, t2)))
        toplam_g += genislik(ax, t1) + genislik(ax, t2)
    yazi(ax, W / 2, y_alt + 70, "Tümör tipine göre kesit sayısı", 30, "regular", SONUK, ha="center")
    ara, y_cip = 70, y_alt + 132
    x = (W - toplam_g - ara * 2) / 2
    for j, (t1, t2, g1, g2) in enumerate(parcalar):
        t1.set_position((x, y_cip))
        t2.set_position((x + g1, y_cip))
        x += g1 + g2
        if j < 2:
            ax.add_patch(Circle((x + ara / 2, y_cip - 12), 5, color=SONUK, zorder=3))
            x += ara

    dipnot(ax, "Veri: Figshare Brain Tumor Dataset · Cheng ve ark. · CC BY 4.0 · anonimleştirilmiş")
    kaydet(fig, ax, yol)


# ----------------------------------------------------------------------------------------
# 2) U-NET MİMARİSİ
# ----------------------------------------------------------------------------------------
def gorsel_unet(veri, n_param: int, yol: Path):
    kanallar = [32, 64, 128, 256, 512]
    cozunurluk = [256, 128, 64, 32, 16]
    yc = [875, 1052, 1203, 1335, 1454]       # her seviyenin dikey merkezi
    yuk = [130, 100, 78, 62, 52]             # blok yüksekliği ~ uzamsal boyut
    gen = [62, 82, 106, 134, 210]            # blok genişliği ~ kanal sayısı
    x_kod = [210, 262, 322, 392]             # kodlayıcı (sol kol) blok merkezleri
    x_coz = [W - x for x in x_kod]           # çözücü (sağ kol) simetrik
    x_dar = W / 2

    fig, ax = tuval()
    baslik_ciz(ax, 2, "MİMARİ", "U-Net mimarisi", "Önce küçültüp anlar, sonra büyütüp işaretler")

    # --- Giriş MR ve çıkış maske (gerçek eğitim kesiti) ---
    konum = {int(k): i for i, k in enumerate(veri["kimlikler"])}
    i = konum.get(ORNEK_KESIT, int(np.argmax(veri["maskeler"].reshape(len(veri["maskeler"]), -1).sum(1))))
    goruntu, maske = veri["goruntuler"][i], veri["maskeler"][i]
    boy = 260
    gx, cx = x_kod[0] - boy / 2, x_coz[0] - boy / 2
    y_resim = 448
    yazi(ax, gx, y_resim - 20, "GİRİŞ · MR", 30, "semibold", SOLUK)
    yazi(ax, cx + boy, y_resim - 20, "ÇIKIŞ · TÜMÖR MASKESİ", 30, "semibold", SOLUK, ha="right")
    mr_ciz(ax, goruntu, maske, gx, y_resim, boy, r=22, kontur=False, dolgu=0)
    mr_ciz(ax, goruntu, maske, cx, y_resim, boy, r=22, sadece_maske=True, dolgu=0.95)

    # Ortada parametre sayısı (modelin kendisi: girişi çıkışa çeviren 7.76 milyon sayı)
    yazi(ax, W / 2, y_resim + 150, f"{n_param / 1e6:.2f}", 104, "black", METIN, ha="center")
    yazi(ax, W / 2, y_resim + 205, "milyon parametre", 36, "regular", SOLUK, ha="center")

    # --- Bloklar ---
    def blok(xm, seviye, darbogaz=False):
        w, h = gen[seviye], yuk[seviye]
        x0, y0 = xm - w / 2, yc[seviye] - h / 2
        for k, renk in ((2, "#0A2530"), (1, "#0D3442")):  # arkadaki "özellik haritası" katmanları
            kutu(ax, x0 + 7 * k, y0 - 7 * k, w, h, 8, renk, z=2)
        if darbogaz:
            kutu(ax, x0, y0, w, h, 8, CAMGOBEGI, z=3)
            yazi(ax, xm, yc[seviye], str(kanallar[seviye]), 34, "bold", ARKA, ha="center", va="center_baseline", zorder=5)
        else:
            kutu(ax, x0, y0, w, h, 8, "#0F4252", kenar_renk=CAMGOBEGI, lw=2.5, z=3)
            yazi(ax, xm, yc[seviye], str(kanallar[seviye]), 32, "bold", METIN, ha="center", va="center_baseline", zorder=5)
        return x0, y0, w, h

    kod = [blok(x_kod[s], s) for s in range(4)]
    coz = [blok(x_coz[s], s) for s in range(4)]
    dar = blok(x_dar, 4, darbogaz=True)

    # Çözünürlük etiketleri (kodlayıcının solunda)
    for s in range(4):
        yazi(ax, kod[s][0] - 20, yc[s], f"{cozunurluk[s]}×{cozunurluk[s]}", 26, "regular", SOLUK,
             ha="right", va="center_baseline")
    yazi(ax, dar[0] - 20, yc[4], "16×16", 26, "regular", SOLUK, ha="right", va="center_baseline")
    yazi(ax, x_dar, dar[1] + dar[3] + 40, "darboğaz", 28, "semibold", SOLUK, ha="center")

    # --- Oklar ---
    gri = "#A9B4C2"
    ok(ax, (x_kod[0], y_resim + boy + 8), (x_kod[0], kod[0][1] - 20), gri)        # giriş -> ilk blok
    ok(ax, (x_coz[0], coz[0][1] - 20), (x_coz[0], y_resim + boy + 8), gri)        # son blok -> çıkış
    # Seviyeler arası dikey oklar: iki bloğun yatayda çakıştığı bölgenin ortasından geçer
    ust_bloklar = kod + [dar]
    for s in range(4):
        a, b = ust_bloklar[s], ust_bloklar[s + 1]
        xo = (max(a[0], b[0]) + min(a[0] + a[2], b[0] + b[2])) / 2
        ok(ax, (xo, a[1] + a[3] + 6), (xo, b[1] - 18), gri)                     # kodlayıcı: aşağı
        ok(ax, (W - xo, b[1] - 18), (W - xo, a[1] + a[3] + 6), gri)             # çözücü: yukarı
    for s in range(4):  # atlama bağlantıları (skip connection)
        ok(ax, (kod[s][0] + kod[s][2] + 24, yc[s]), (coz[s][0] - 12, yc[s]), CAMGOBEGI, lw=4)

    # Kol başlıkları: her kolun başında, giriş/çıkış oklarının yanında
    y_kol = (y_resim + boy + kod[0][1]) / 2 - 4
    yazi(ax, x_kod[0] + 34, y_kol, "Kodlayıcı · ne var?", 32, "semibold", METIN, va="center_baseline")
    yazi(ax, x_coz[0] - 34, y_kol, "Çözücü · nerede?", 32, "semibold", METIN, ha="right", va="center_baseline")

    # --- Açıklama satırı (çizilmiş mini oklarla) ---
    y_ac = 1612
    ogeler = [(gri, "down", "küçült"), (gri, "up", "büyüt"), (CAMGOBEGI, "right", "atlama bağlantısı")]
    parcalar, toplam_g = [], 0
    for renk, yon, ad in ogeler:
        t = yazi(ax, 0, -100, ad, 34, "regular", METIN, va="center_baseline")
        parcalar.append((renk, yon, t, genislik(ax, t)))
        toplam_g += 44 + 14 + genislik(ax, t)
    ara = 56
    x = (W - toplam_g - 2 * ara) / 2
    for renk, yon, t, g in parcalar:
        if yon == "down":
            ok(ax, (x + 22, y_ac - 26), (x + 22, y_ac + 24), renk, kafa=24)
        elif yon == "up":
            ok(ax, (x + 22, y_ac + 24), (x + 22, y_ac - 26), renk, kafa=24)
        else:
            ok(ax, (x - 2, y_ac), (x + 46, y_ac), renk, kafa=24)
        t.set_position((x + 58, y_ac))
        x += 58 + g + ara
    yazi(ax, W / 2, 1700, "Her kutu: 2 × (3×3 konvolüsyon + BatchNorm + ReLU)", 30, "regular", SOLUK,
         ha="center", maks_genislik=W - 2 * KENAR_BOSLUGU)
    yazi(ax, W / 2, 1748, "Çıkış: her piksel için tümör olasılığı (0–1)", 30, "regular", SOLUK,
         ha="center", maks_genislik=W - 2 * KENAR_BOSLUGU)

    dipnot(ax, "U-Net: Ronneberger ve ark., 2015 · Örnek kesit: Figshare Brain Tumor Dataset (CC BY 4.0)")
    kaydet(fig, ax, yol)


# ----------------------------------------------------------------------------------------
# 3) EĞİTİM EKRANI (terminal)
# ----------------------------------------------------------------------------------------
def gorsel_terminal(kok: Path, yol: Path):
    gpu, toplam, epochlar = log_oku(kok)
    test = test_oku(kok)
    n_egitim = n_dogrulama = None
    metin = (kok / "ciktilar" / "egitim_log.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Eğitim: (\d+) kesit \| Doğrulama: (\d+)", metin)
    if m:
        n_egitim, n_dogrulama = int(m.group(1)), int(m.group(2))
    ort_sure = np.mean([e["sure"] for e in epochlar])

    # Gösterilecek epoch'lar; en iyi epoch listede yoksa o da eklenir
    istenen = {1, 2, 3, 5, 10, 15, 20, 30, 40}
    en_iyi = test["en_iyi_epoch"] if test else max(epochlar, key=lambda e: e["dogrulama_dice"])["epoch"]
    goster = [e for e in epochlar if e["epoch"] in istenen or e["epoch"] == en_iyi]

    fig, ax = tuval()
    toplam_dk = ort_sure * (toplam or len(epochlar)) / 60
    baslik_ciz(ax, 3, "EĞİTİM", "Ekran kartında eğitim",
               f"{toplam} epoch · epoch başına ~{ort_sure:.0f} sn · toplam ~{toplam_dk:.0f} dk")

    # Pencere
    px0, py0, pw = 44, 392, W - 88
    satir_h, boy = 60, 38
    fp = font("mono", boy)
    t = ax.text(0, -100, "0" * 20, fontproperties=fp)
    kar = genislik(ax, t) / 20  # tek karakter genişliği (eş aralıklı font)
    t.remove()

    satirlar = []  # her satır: [(metin, renk, kalın)]
    satirlar.append([("$ ", CAMGOBEGI, True), ("python egit.py", METIN, False)])
    gpu_parca = gpu.replace(" Laptop GPU", "")
    satirlar.append([("Cihaz  ", SOLUK, False), (gpu_parca, METIN, True)])
    if gpu_parca != gpu:
        satirlar.append([("       Laptop GPU", METIN, True)])
    if n_egitim:
        satirlar.append([("Veri   ", SOLUK, False), (f"{n_egitim} eğitim · {n_dogrulama} doğrulama", METIN, False)])
    satirlar.append([])
    satirlar.append([("# doğrulama: eğitimde görülmeyen hastalar", "#6E7E94", False)])
    epoch_satir_bas = len(satirlar)
    for e in goster:
        satirlar.append([
            (f"Epoch {e['epoch']:>2}/{toplam}  ", SOLUK, False),
            ("kayıp ", SOLUK, False), (f"{e['dogrulama_kayip']:.2f}  ", METIN, False),
            ("Dice ", SOLUK, False), (f"{e['dogrulama_dice']:.2f}", CAMGOBEGI_ACIK, True),
        ])
    satirlar.append([])
    if test:
        satirlar.append([("En iyi model: ", SOLUK, False), (f"epoch {test['en_iyi_epoch']}", METIN, True),
                         (" kaydedildi", SOLUK, False)])
        satirlar.append([("TEST ", CAMGOBEGI_ACIK, True), (f"{test['hasta']} yeni hasta  ", METIN, False),
                         ("Dice ", SOLUK, False), (f"{test['dice']:.2f}", CAMGOBEGI_ACIK, True)])
    else:
        satirlar.append([("Eğitim sürüyor...", SOLUK, False)])

    baslik_h, ic_bosluk = 74, 44
    ph = baslik_h + ic_bosluk + len(satirlar) * satir_h + ic_bosluk - 16
    kutu(ax, px0, py0, pw, ph, 26, PANEL, kenar_renk=KENAR, lw=2, z=2)
    # Başlık çubuğu
    kutu(ax, px0, py0, pw, baslik_h, 26, "#172231", z=3)
    ax.add_patch(Rectangle((px0, py0 + baslik_h - 26), pw, 26, color="#172231", zorder=3))
    ax.plot([px0, px0 + pw], [py0 + baslik_h, py0 + baslik_h], color=KENAR, lw=px(2), zorder=4)
    for k, renk in enumerate(("#3A4658", "#3A4658", "#3A4658")):
        ax.add_patch(Circle((px0 + 40 + k * 34, py0 + baslik_h / 2), 9, color=renk, zorder=4))
    yazi(ax, px0 + pw / 2, py0 + baslik_h / 2, "egit.py — U-Net eğitimi", 28, "semibold", SOLUK,
         ha="center", va="center_baseline", zorder=5)

    # Satırlar + Dice çubukları
    x_yazi = px0 + 40
    y = py0 + baslik_h + ic_bosluk + boy * 0.75
    uzunluk = max(sum(len(p[0]) for p in s) for s in satirlar[epoch_satir_bas:epoch_satir_bas + len(goster)])
    cubuk_x = x_yazi + uzunluk * kar + 26
    cubuk_w = px0 + pw - 40 - cubuk_x
    for n, s in enumerate(satirlar):
        sutun = 0
        for parca, renk, kalin in s:
            ax.text(x_yazi + sutun * kar, y, parca, fontproperties=font("mono_bold" if kalin else "mono", boy),
                    color=renk, ha="left", va="baseline", zorder=5)
            sutun += len(parca)
        j = n - epoch_satir_bas
        if 0 <= j < len(goster):
            e = goster[j]
            if e["epoch"] == en_iyi:  # en iyi epoch satırını hafifçe vurgula
                kutu(ax, px0 + 14, y - boy * 0.85, pw - 28, satir_h - 4, 10, CAMGOBEGI, alpha=0.13, z=3)
            kutu(ax, cubuk_x, y - 22, cubuk_w, 16, 8, "#223044", z=4)
            if e["dogrulama_dice"] > 0.005:
                kutu(ax, cubuk_x, y - 22, max(cubuk_w * e["dogrulama_dice"], 16), 16, 8, CAMGOBEGI, z=5)
        y += satir_h

    dipnot(ax, "PyTorch · kayıp: BCE + Dice · AdamW · bfloat16 karışık hassasiyet")
    kaydet(fig, ax, yol)


# ----------------------------------------------------------------------------------------
# 4) ÖĞRENME EĞRİSİ
# ----------------------------------------------------------------------------------------
def gorsel_egri(kok: Path, yol: Path):
    gunluk, kaynak = gunluk_oku(kok)
    test = test_oku(kok)
    ep = np.array([g["epoch"] for g in gunluk])
    dd = np.array([g["dogrulama_dice"] for g in gunluk])
    ed = np.array([g["egitim_dice"] for g in gunluk])
    dk = np.array([g["dogrulama_kayip"] for g in gunluk])
    toplam = log_oku(kok)[1] or int(ep.max())
    i_en = int(np.argmax(dd))
    en_iyi_epoch, en_iyi_dice = int(ep[i_en]), float(dd[i_en])

    fig, ax = tuval()
    baslik_ciz(ax, 4, "SONUÇ", "Model öğrendi", "Epoch ilerledikçe Dice skoru yükseldi")

    # Kahraman sayı: en iyi doğrulama Dice'ı (kaydedilen model)
    t = yazi(ax, KENAR_BOSLUGU - 8, 612, f"{en_iyi_dice:.2f}", 250, "black", METIN)
    xs = KENAR_BOSLUGU - 8 + genislik(ax, t) + 36
    yazi(ax, xs, 478, "Dice skoru", 46, "bold", METIN)
    yazi(ax, xs, 532, f"en iyi · epoch {en_iyi_epoch}", 36, "regular", CAMGOBEGI_ACIK)
    yazi(ax, xs, 580, "uzman çizimiyle örtüşme", 32, "regular", SOLUK, maks_genislik=W - xs - 40)
    yazi(ax, xs, 620, "(1.00 = birebir aynı)", 32, "regular", SOLUK, maks_genislik=W - xs - 40)

    # Lejant (grafiğin üstünde, tek satır)
    y_lej = 708
    ax.plot([KENAR_BOSLUGU, KENAR_BOSLUGU + 44], [y_lej, y_lej], color=CAMGOBEGI, lw=px(8),
            solid_capstyle="round", zorder=3)
    t1 = yazi(ax, KENAR_BOSLUGU + 60, y_lej, "Doğrulama", 34, "semibold", METIN, va="center_baseline")
    x2 = KENAR_BOSLUGU + 60 + genislik(ax, t1) + 50
    ax.plot([x2, x2 + 44], [y_lej, y_lej], color="#6B7889", lw=px(5), solid_capstyle="round", zorder=3)
    yazi(ax, x2 + 60, y_lej, "Eğitim", 34, "regular", SOLUK, va="center_baseline")

    # Grafik alanı (piksel kutusu -> figür oranı)
    gx0, gx1, gy0, gy1 = 150, 1010, 768, 1340
    gax = fig.add_axes((gx0 / W, 1 - gy1 / H, (gx1 - gx0) / W, (gy1 - gy0) / H))
    gax.set_facecolor("none")
    for s in gax.spines.values():
        s.set_visible(False)
    gax.set_xlim(0.5, toplam + 0.5)
    gax.set_ylim(0, 1.0)
    yt = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    gax.set_yticks(yt)
    gax.set_yticklabels([f"{v:.1f}" for v in yt])
    xt = [1, 10, 20, 30, 40] if toplam == 40 else sorted({1, *range(10, toplam + 1, 10), toplam})
    gax.set_xticks(xt)
    gax.tick_params(length=0, pad=14, labelcolor=SOLUK)
    for lab in gax.get_xticklabels() + gax.get_yticklabels():
        lab.set_fontproperties(font("regular", 30))
    gax.grid(axis="y", color=KENAR, lw=px(2))
    gax.set_axisbelow(True)
    gax.axhline(0, color="#33415A", lw=px(2.5), zorder=1)
    cizgi = dict(solid_joinstyle="round", solid_capstyle="round", clip_on=False)  # 0'daki uç kesilmesin
    gax.plot(ep, ed, color="#6B7889", lw=px(5), zorder=2, **cizgi)
    gax.plot(ep, dd, color=CAMGOBEGI, lw=px(16), alpha=0.18, zorder=3, **cizgi)
    gax.plot(ep, dd, color=CAMGOBEGI, lw=px(7), zorder=4, **cizgi)
    gax.scatter([en_iyi_epoch], [en_iyi_dice], s=px(34) ** 2, color=CAMGOBEGI, edgecolors=ARKA,
                linewidths=px(5), zorder=5, clip_on=False)
    gax.annotate(f"{en_iyi_dice:.2f}", (en_iyi_epoch, en_iyi_dice), xytext=(0, px(40)),
                 textcoords="offset points", ha="center", va="bottom", color=METIN,
                 fontproperties=font("bold", 36), zorder=6,
                 bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.4", fc=ARKA, ec="none", alpha=0.85))
    gax.annotate(f"başlangıç {dd[0]:.2f}", (ep[0], dd[0]), xytext=(px(22), px(26)),
                 textcoords="offset points", ha="left", va="bottom", color=SOLUK,
                 fontproperties=font("regular", 28), zorder=6)
    yazi(ax, (gx0 + gx1) / 2, gy1 + 96, "epoch", 30, "regular", SOLUK, ha="center")

    # Alt kartlar: kayıp düşüşü ve görülmemiş hastalarda test sonucu
    ky, kh, kw = 1490, 190, (W - 2 * KENAR_BOSLUGU - 24) / 2
    kartlar = [
        ("Doğrulama kaybı", f"{dk[0]:.2f} → {dk[-1]:.2f}", f"epoch 1 → {int(ep[-1])}"),
        (f"Test · {test['hasta']} yeni hasta" if test else "Test",
         f"Dice {test['dice']:.2f}" if test else "—",
         "model hiç görmedi" if test else "eğitim sürüyor"),
    ]
    for k, (ust, deger, alt) in enumerate(kartlar):
        x0 = KENAR_BOSLUGU + k * (kw + 24)
        kutu(ax, x0, ky, kw, kh, 22, PANEL, kenar_renk=KENAR, lw=2, z=2)
        yazi(ax, x0 + 32, ky + 54, ust, 30, "semibold", SOLUK, maks_genislik=kw - 64)
        yazi(ax, x0 + 30, ky + 122, deger, 56, "bold", METIN, maks_genislik=kw - 60)
        yazi(ax, x0 + 32, ky + 164, alt, 28, "regular", SONUK, maks_genislik=kw - 64)

    dipnot(ax, "Dice: modelin işaretlediği alan ile uzmanın çizdiği alanın örtüşmesi")
    kaydet(fig, ax, yol)
    return dict(kaynak=kaynak, en_iyi_epoch=en_iyi_epoch, en_iyi_dice=en_iyi_dice,
                son_dice=float(dd[-1]), son_epoch=int(ep[-1]), test=test)


# ----------------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Video için 4 dikey görsel (1080x1920) üretir.")
    p.add_argument("--sadece", type=int, nargs="+", choices=[1, 2, 3, 4], default=[1, 2, 3, 4],
                   help="Sadece bu görselleri üret (ör. --sadece 1 2)")
    args = p.parse_args()

    kok = Path(__file__).resolve().parent
    cikti = kok / "ciktilar" / "video_gorselleri"
    cikti.mkdir(parents=True, exist_ok=True)
    plt.rcParams["text.antialiased"] = True

    veri = egitim_verisini_yukle(kok) if {1, 2} & set(args.sadece) else None
    if 1 in args.sadece:
        print("1) Veri görseli...")
        gorsel_veri(veri, cikti / "1_veri.png")
    if 2 in args.sadece:
        print("2) U-Net mimarisi...")
        gorsel_unet(veri, parametre_sayisi(), cikti / "2_unet_mimarisi.png")
    if 3 in args.sadece:
        print("3) Eğitim ekranı...")
        gorsel_terminal(kok, cikti / "3_egitim_ekrani.png")
    if 4 in args.sadece:
        print("4) Öğrenme eğrisi...")
        ozet = gorsel_egri(kok, cikti / "4_ogrenme_egrisi.png")
        print(f"   Kaynak: {ozet['kaynak']} | en iyi doğrulama Dice {ozet['en_iyi_dice']:.3f} "
              f"(epoch {ozet['en_iyi_epoch']}) | son epoch {ozet['son_epoch']} Dice {ozet['son_dice']:.3f}")
        if ozet["test"]:
            print(f"   Test: {ozet['test']['hasta']} hasta, Dice {ozet['test']['dice']:.3f}")


if __name__ == "__main__":
    main()
