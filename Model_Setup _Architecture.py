#===================================  Cell 1 - Model Setup ==================================

# *************** Model Setup & Fine-tuning  ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
import torch.optim as optim
import os

# تحديد model
MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# *************** تحميل model و تعديله ***************

model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** Freezing Weights ***************

for name, param in model.named_parameters():
    if 'classifier' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# نقل النموذج إلى GPU
model.to(device)
print(f" تم بناء نموذج {MODEL_NAME} بنجاح.")

# *************** Optimizer & Loss ***************

#  تحديد Loss Function
criterion = nn.CrossEntropyLoss()


optimizer = optim.AdamW(model.parameters(), lr=1e-4)

print("Optimizer and Loss setup complete.")








#===================================  Cell 2 - Model Setup ==================================


# *************** Model Setup & Fine-tuning (Unfrozen Layers) ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
import torch.optim as optim
import os

# تحديد model
MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# *************** تحميل model و تعديله ***************
model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** Freezing Weights - STRATEGY CHANGE ***************

# فك تجميد الطبقة النهائية (classifier) وآخر 4 طبقات من الـ Encoder
for name, param in model.named_parameters():
    # فك تجميد الـ classifier وآخر أربع طبقات (8، 9، 10، و 11)
    if 'classifier' in name or 'encoder.layer.8' in name or 'encoder.layer.9' in name or 'encoder.layer.10' in name or 'encoder.layer.11' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# نقل النموذج إلى GPU
model.to(device)
print(f" تم فك تجميد 4 طبقات إضافية. النموذج جاهز لتعلم ميزات لغة الإشارة.")

# *************** Optimizer & Loss ***************
criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(model.parameters(), lr=1e-4)
print("Optimizer and Loss setup complete.")





#===================================  Cell 3 - Model Setup ==================================

# *************** Model Setup & Fine-tuning (FINAL SETUP) ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
import torch.optim as optim
from torch.optim import lr_scheduler
import os

# تحديد model
MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# *************** تحميل model و تعديله ***************
model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** Freezing Weights - STRATEGY CHANGE ***************

# فك تجميد الطبقة النهائية (classifier) وآخر 4 طبقات من الـ Encoder
for name, param in model.named_parameters():
    # فك تجميد الـ classifier وآخر أربع طبقات (8، 9، 10، و 11)
    if 'classifier' in name or 'encoder.layer.8' in name or 'encoder.layer.9' in name or 'encoder.layer.10' in name or 'encoder.layer.11' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# نقل النموذج إلى GPU
model.to(device)
print(f" تم فك تجميد 4 طبقات إضافية. النموذج جاهز لتعلم ميزات لغة الإشارة.")

# *************** Optimizer & Loss ***************
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

# *************** Learning Rate Scheduler ***************
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.1,
    patience=2
)

print("Optimizer and Scheduler setup complete.")



#===================================  Cell 4 - Model Setup ==================================

# *************** Model Setup & Fine-tuning (FINAL SETUP - WITH LOADING) ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
import torch.optim as optim
from torch.optim import lr_scheduler
import os

# تحديد model
MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# تحديد مسار ملف الأوزان
MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'

# *************** تحميل model و تعديله ***************
model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** تحميل الأوزان القياسية ***************
try:
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print("تم تحميل الأوزان القياسية (96.18%) بنجاح كنقطة انطلاق.")
except FileNotFoundError:
    print("فشل تحميل الأوزان، سيتم التدريب من الأوزان الأولية (Standard ViT).")

# *************** Freezing Weights - STRATEGY CHANGE ***************

for name, param in model.named_parameters():

    if 'classifier' in name or 'encoder.layer.8' in name or 'encoder.layer.9' in name or 'encoder.layer.10' in name or 'encoder.layer.11' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# نقل النموذج إلى GPU
model.to(device)
print(f"تم فك تجميد 4 طبقات إضافية. النموذج جاهز لتعلم ميزات لغة الإشارة.")

# *************** Optimizer & Loss ***************
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

# *************** Learning Rate Scheduler ***************
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.1,
    patience=2
)

print("Optimizer and Scheduler setup complete.")



#===================================  Cell 5 - Model Setup ==================================

# *************** Model Setup & Fine-tuning (FINAL SETUP 2 - WITH LOADING) ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
import torch.optim as optim
from torch.optim import lr_scheduler
import os

# تحديد model
MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'

# *************** تحميل model و تعديله ***************
model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** تحميل الأوزان القياسية ***************
try:
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print("تم تحميل الأوزان القياسية (96.18%) بنجاح كنقطة انطلاق.")
except FileNotFoundError:
    print("فشل تحميل الأوزان، سيتم التدريب من الأوزان الأولية (Standard ViT).")

# *************** Freezing Weights - STRATEGY CHANGE ***************

for name, param in model.named_parameters():

    if 'classifier' in name or 'encoder.layer.8' in name or 'encoder.layer.9' in name or 'encoder.layer.10' in name or 'encoder.layer.11' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# نقل النموذج إلى GPU
model.to(device)
print(f"تم فك تجميد 4 طبقات إضافية. النموذج جاهز لتعلم ميزات لغة الإشارة.")

# *************** Optimizer & Loss ***************
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=8e-5)
# *************** Learning Rate Scheduler ***************
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.1,
    patience=2
)

print("Optimizer and Scheduler setup complete.")



#===================================  Cell 6 - Model Setup ==================================


# *************** Model Setup & Fine-tuning (FINAL SETUP 3 - WITH DROPOUT) ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
import torch.optim as optim
from torch.optim import lr_scheduler
import os

MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'

# *************** تحميل model و تعديله ***************
base_model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** تحميل weights ***************
try:
    base_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print("تم تحميل weights (0.9717%) بنجاح كنقطة انطلاق.")
except FileNotFoundError:
    print("فشل تحميل weights سيتم التدريب من weights الأولية (Standard ViT).")

#  تعريف نموذج لإضافة طبقة Dropout
class ViTWithDropout(nn.Module):
    def __init__(self, base_vit_model, dropout_prob=0.3):
        super().__init__()
        self.vit = base_vit_model.vit
        self.num_labels = base_vit_model.num_labels
        self.config = base_vit_model.config

        # إضافة طبقة Dropout
        self.dropout = nn.Dropout(dropout_prob)
        # استخدام الـ Classifier الأصلي
        self.classifier = base_vit_model.classifier

        # تعريف Loss Function لاستخدامها في forward pass
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, pixel_values, labels=None):
        outputs = self.vit(pixel_values=pixel_values)
        sequence_output = outputs.last_hidden_state

        pooled_output = sequence_output[:, 0]

        # تطبيق Dropout قبل الـ Classifier
        pooled_output = self.dropout(pooled_output)

        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss = self.criterion(logits, labels)

        return (loss, logits) if loss is not None else logits

model = ViTWithDropout(base_model, dropout_prob=0.3)
# -------------------- نهاية تعديل Dropout --------------------


# *************** Freezing Weights - STRATEGY CHANGE ***************

for name, param in model.named_parameters():
    # فك تجميد الـ classifier وآخر أربع طبقات (8، 9، 10، و 11)
    if 'classifier' in name or 'encoder.layer.8' in name or 'encoder.layer.9' in name or 'encoder.layer.10' in name or 'encoder.layer.11' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

# نقل النموذج إلى GPU
model.to(device)
print(f"تم فك تجميد 4 طبقات إضافية وتم إضافة Dropout. النموذج جاهز للتدريب على GPU.")

# *************** Optimizer & Loss ***************
criterion = nn.CrossEntropyLoss()
# التعديل: خفض معدل التعلم الأساسي لخطوات أدق (8e-5)
optimizer = optim.AdamW(model.parameters(), lr=8e-5)

# *************** Learning Rate Scheduler ***************
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.1,
    patience=2
)

print("Optimizer and Scheduler setup complete.")


#===================================  Cell 7 - Model Setup ==================================


# *************** Model Setup & Fine-tuning (FINAL VERSION: FULL FINE-TUNING + DROPOUT) ***************

import torch
import torch.nn as nn
from transformers import ViTForImageClassification
import torch.optim as optim
from torch.optim import lr_scheduler
import os

# تحديد model
MODEL_NAME = 'google/vit-base-patch16-224'
NUM_CLASSES = 31
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'

# *************** تحميل model و تعديله (النموذج الأساسي) ***************
base_model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)

# *************** تحميل weights(0.9717) ***************
try:
    # تحميل الأوزان إلى النموذج الأساسي
    base_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print("تم تحميل weights (0.9717%) بنجاح كنقطة انطلاق.")
except FileNotFoundError:
     print("فشل تحميل weights سيتم التدريب من weights الأولية (Standard ViT).")

class ViTWithDropout(nn.Module):
    def __init__(self, base_vit_model, dropout_prob=0.3):
        super().__init__()
        self.vit = base_vit_model.vit
        self.num_labels = base_vit_model.num_labels
        self.config = base_vit_model.config

        # إضافة طبقة Dropout بنسبة 30%
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = base_vit_model.classifier
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, pixel_values, labels=None):
        outputs = self.vit(pixel_values=pixel_values)
        sequence_output = outputs.last_hidden_state

        # الحصول على الـ [CLS] Token
        pooled_output = sequence_output[:, 0]

        # تطبيق Dropout قبل الـ Classifier
        pooled_output = self.dropout(pooled_output)

        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss = self.criterion(logits, labels)

        return (loss, logits) if loss is not None else logits

# إنشاء النموذج النهائي الذي سيتم تدريبه
model = ViTWithDropout(base_model, dropout_prob=0.3)
# -------------------- نهاية تعديل Dropout --------------------


# *************** Freezing Weights (FULL FINE-TUNING) ***************

for name, param in model.named_parameters():
    param.requires_grad = True

# نقل النموذج إلى GPU
model.to(device)
print(f"تم إلغاء تجميد جميع طبقات ViT وإضافة Dropout. النموذج جاهز للتعلم العميق.")

# *************** Optimizer & Loss ***************
criterion = nn.CrossEntropyLoss()
# التعديل: رفع معدل التعلم ليتناسب مع Full Fine-tuning
optimizer = optim.AdamW(model.parameters(), lr=1e-4)

# *************** Learning Rate Scheduler ***************
scheduler = lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.1,
    patience=2
)

print("Optimizer and Scheduler setup complete.")