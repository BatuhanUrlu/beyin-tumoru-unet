"""PyTorch Dataset: işlenmiş .npz dosyasını okur, eğitimde veri artırma (augmentation) uygular."""
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2


class BeyinMRVeriSeti(Dataset):
    def __init__(self, npz_yolu: str, artirma: bool = False):
        veri = np.load(npz_yolu)
        self.goruntuler = veri["goruntuler"]  # (N, H, W) uint8
        self.maskeler = veri["maskeler"]      # (N, H, W) 0/1
        self.etiketler = veri["etiketler"]
        self.pidler = veri["pidler"]
        self.kimlikler = veri["kimlikler"]

        # Veri artırma: az veriyle daha iyi genelleme için her epoch'ta görüntüyü
        # hafifçe döndür / kaydır / aynala / parlaklığını değiştir.
        # Maske de görüntüyle birlikte aynı şekilde dönüştürülür.
        self.donusum = None
        if artirma:
            self.donusum = v2.Compose([
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            ])
            self.parlaklik = v2.ColorJitter(brightness=0.2, contrast=0.2)

    def __len__(self):
        return len(self.goruntuler)

    def __getitem__(self, i):
        goruntu = tv_tensors.Image(torch.from_numpy(self.goruntuler[i]).unsqueeze(0).float() / 255.0)
        maske = tv_tensors.Mask(torch.from_numpy(self.maskeler[i]).unsqueeze(0))
        if self.donusum is not None:
            goruntu, maske = self.donusum(goruntu, maske)
            goruntu = self.parlaklik(goruntu)
        return goruntu.as_subclass(torch.Tensor), maske.as_subclass(torch.Tensor).float()
