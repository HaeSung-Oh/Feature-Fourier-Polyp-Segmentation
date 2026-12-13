import os
import glob
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

def imread_kor(filePath, mode=cv2.IMREAD_UNCHANGED):
    stream = open(filePath.encode("utf-8"), "rb")
    bytes_ = bytearray(stream.read())
    numpyArray = np.asarray(bytes_, dtype=np.uint8)
    return cv2.imdecode(numpyArray, mode)


class MedicalAugmentation:
    def __init__(self,
                 geom_prob=0.5,
                 rotation_range=20,

                 jitter_prob=0.5,          # choose ONE among 4 with this prob
                 brightness=0.3,
                 contrast=0.3,
                 saturation=0.3,
                 hue=0.1,

                 blur_prob=0.5,            # independent prob (separate)
                 blur_kernel_size=5,
                 blur_sigma=(0.1, 2.0)):
        self.geom_prob = geom_prob
        self.rotation_range = rotation_range

        self.jitter_prob = jitter_prob
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

        self.blur_prob = blur_prob
        self.blur_kernel_size = blur_kernel_size
        self.blur_sigma = blur_sigma

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def _denorm(self, image):
        return torch.clamp(image * self.std + self.mean, 0, 1)

    def _renorm(self, image_denorm):
        image_denorm = torch.clamp(image_denorm, 0, 1)
        return (image_denorm - self.mean) / self.std

    def _apply_one_jitter(self, img):
        # pick exactly one among brightness/contrast/saturation/hue
        op = random.choice(["brightness", "contrast", "saturation", "hue"])
        if op == "brightness":
            # factor in [max(0,1-b), 1+b]
            b = self.brightness
            factor = random.uniform(max(0.0, 1 - b), 1 + b)
            return TF.adjust_brightness(img, factor)
        if op == "contrast":
            c = self.contrast
            factor = random.uniform(max(0.0, 1 - c), 1 + c)
            return TF.adjust_contrast(img, factor)
        if op == "saturation":
            s = self.saturation
            factor = random.uniform(max(0.0, 1 - s), 1 + s)
            return TF.adjust_saturation(img, factor)
        if op == "hue":
            # hue factor in [-h, h]
            h = self.hue
            factor = random.uniform(-h, h)
            return TF.adjust_hue(img, factor)

    def __call__(self, image, mask):
        img = self._denorm(image)

        # ---- Geometry: pick at most ONE ----
        if random.random() < self.geom_prob:
            op = random.choice(["hflip", "vflip", "rotate"])
            if op == "hflip":
                img = TF.hflip(img); mask = TF.hflip(mask)
            elif op == "vflip":
                img = TF.vflip(img); mask = TF.vflip(mask)
            else:
                angle = random.uniform(-self.rotation_range, self.rotation_range)
                img = TF.rotate(img, angle, interpolation=TF.InterpolationMode.BILINEAR)
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)

        # ---- Jitter: pick exactly ONE among 4 ----
        if random.random() < self.jitter_prob:
            img = self._apply_one_jitter(img)

        # ---- Blur: independent ----
        if random.random() < self.blur_prob:
            sigma = random.uniform(self.blur_sigma[0], self.blur_sigma[1])
            img = TF.gaussian_blur(img, kernel_size=self.blur_kernel_size, sigma=sigma)

        image_norm = self._renorm(img)
        mask = (mask >= 0.5).float()
        return image_norm, mask


# ---------------------------
# Dataset
# ---------------------------
class ImagesDataset(Dataset):
    def __init__(self, image_path_list, target_path_list, base_size=352, is_train=False, augmentation=None):
        self.image_path_list = image_path_list
        self.target_path_list = target_path_list
        self.base_size = base_size
        self.is_train = is_train
        self.augmentation = augmentation

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.image_path_list)

    def __getitem__(self, idx):
        image_path = self.image_path_list[idx]
        mask_path = self.target_path_list[idx]

        image_bgr = imread_kor(image_path, mode=cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask = imread_kor(mask_path, mode=cv2.IMREAD_GRAYSCALE)

        mask = (mask > 127).astype(np.uint8) * 255

        image = torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).contiguous().float() / 255.0

        bs = self.base_size
        if tuple(image.shape[-2:]) != (bs, bs):
            image = F.interpolate(image.unsqueeze(0), size=(bs, bs), mode='bilinear', align_corners=False).squeeze(0)
        if tuple(mask.shape[-2:]) != (bs, bs):
            mask = F.interpolate(mask.unsqueeze(0), size=(bs, bs), mode='nearest').squeeze(0)

        image = (image - self.mean) / self.std
        mask = (mask >= 0.5).float()

        if self.is_train and self.augmentation is not None:
            image, mask = self.augmentation(image, mask)

        return image, mask, image_path

# ---------------------------

def _list_images(folder):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    files = sorted(files)
    return files

def _match_image_mask_pairs(images_dir, masks_dir, strict=True):
    img_files = _list_images(images_dir)
    msk_files = _list_images(masks_dir)

    msk_map = {}
    for m in msk_files:
        stem = os.path.splitext(os.path.basename(m))[0]
        if stem not in msk_map:
            msk_map[stem] = m

    img_list, msk_list = [], []
    missing = 0
    for img in img_files:
        stem = os.path.splitext(os.path.basename(img))[0]
        if stem in msk_map:
            img_list.append(img)
            msk_list.append(msk_map[stem])
        else:
            missing += 1

    if missing > 0:
        msg = f"[WARN] Missing masks: {missing} images in {images_dir} (excluded)."
        print(msg)

    if len(img_list) == 0:
        raise RuntimeError(f"No matched image-mask pairs found. Check: images={images_dir}, masks={masks_dir}")

    return img_list, msk_list

