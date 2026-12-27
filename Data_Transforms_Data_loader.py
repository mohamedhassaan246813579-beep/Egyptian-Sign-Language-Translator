#===================================  Cell 1 - Transforms ==================================


#*************** ViT Image Preprocessing & Transforms ***************

import torch
from torchvision import transforms
from transformers import ViTImageProcessor
import os

# تحديد موديل vit
MODEL_NAME = 'google/vit-base-patch16-224'

processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
normalize_mean = processor.image_mean
normalize_std = processor.image_std
IMAGE_SIZE = processor.size['height']

print(f"Vit size : {IMAGE_SIZE}x{IMAGE_SIZE}")

# ***************Training Set Transformations ***************

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    # Augmentation
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),

    transforms.ToTensor(),
    transforms.Normalize(mean=normalize_mean, std=normalize_std)
])

# *************** Test/Verification Set Transformations ***************


test_val_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=normalize_mean, std=normalize_std)
])


#===================================  Cell 2 - Transforms ==================================


#*************** ViT Image Preprocessing & Transforms (ENHANCED) ***************

import torch
from torchvision import transforms
from transformers import ViTImageProcessor
import os

# تحديد موديل vit
MODEL_NAME = 'google/vit-base-patch16-224'

processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
normalize_mean = processor.image_mean
normalize_std = processor.image_std
IMAGE_SIZE = processor.size['height']

print(f"Vit size : {IMAGE_SIZE}x{IMAGE_SIZE}")

# *************** Training Set Transformations (Enhanced) ***************

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    #  Augmentation القوية
    transforms.RandomRotation(15), # زيادة الدوران إلى 15 درجة
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1), # زيادة تغيير الألوان

    # إضافة تحويلات حاسمة:
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10), # تحريك وتكبير/تصغير عشوائي
    transforms.RandomHorizontalFlip(), # قلب الصورة أفقياً

    transforms.ToTensor(),
    transforms.Normalize(mean=normalize_mean, std=normalize_std)
])

# *************** Test/Verification Set Transformations ***************
# (لا تغيير في التحويلات الخاصة بالاختبار)

test_val_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=normalize_mean, std=normalize_std)
])

print("\n Transforms updated with Aggressive Augmentation.")






#===================================  Cell 3 - Transforms ==================================


#*************** ViT Image Preprocessing & Transforms (ENHANCED 2) ***************

import torch
from torchvision import transforms
from transformers import ViTImageProcessor
import os

# تحديد موديل vit
MODEL_NAME = 'google/vit-base-patch16-224'

processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
normalize_mean = processor.image_mean
normalize_std = processor.image_std
IMAGE_SIZE = processor.size['height']

print(f"Vit size : {IMAGE_SIZE}x{IMAGE_SIZE}")

# ***************Training Set Transformations (Enhanced) ***************

train_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.1),


    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),
    transforms.Normalize(mean=normalize_mean, std=normalize_std)
])

# *************** Test/Verification Set Transformations ***************

test_val_transforms = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=normalize_mean, std=normalize_std)
])

print("\nTransforms updated with Aggressive Augmentation.")




#========================================================================================================================================




#===================================  Cell 1 - Data Loader ==================================

# *************** تعريف Dtata loadrs ***************
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

PROCESSED_DATA_OUT = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Split'
BATCH_SIZE = 32

train_dataset = datasets.ImageFolder(os.path.join(PROCESSED_DATA_OUT, 'train'), transform=train_transforms)
val_dataset = datasets.ImageFolder(os.path.join(PROCESSED_DATA_OUT, 'val'), transform=test_val_transforms)
test_dataset = datasets.ImageFolder(os.path.join(PROCESSED_DATA_OUT, 'test'), transform=test_val_transforms)


train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

class_names = train_dataset.classes
print(f" تم تعريف DataLoaders بنجاح. عدد الفئات: {len(class_names)}")




#===================================  Cell 1 - Data Loader ==================================


# *************** تعريف Dtata loadrs 2  ***************
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

PROCESSED_DATA_OUT = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Split'
# التعديل: مضاعفة حجم الدفعة
BATCH_SIZE = 64

#   تعريف مجموعات البيانات (Datasets)
train_dataset = datasets.ImageFolder(os.path.join(PROCESSED_DATA_OUT, 'train'), transform=train_transforms)
val_dataset = datasets.ImageFolder(os.path.join(PROCESSED_DATA_OUT, 'val'), transform=test_val_transforms)
test_dataset = datasets.ImageFolder(os.path.join(PROCESSED_DATA_OUT, 'test'), transform=test_val_transforms)


#  إنشاء DataLoaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)


class_names = train_dataset.classes
print(f" تم تعريف DataLoaders بنجاح. عدد الفئات: {len(class_names)}")