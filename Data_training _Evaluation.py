#=================================== Training and Testing - Cell 4 ==================================

#============================ Training Data 4 ============================

import torch
import time
from tqdm import tqdm
from torch.optim import lr_scheduler

NUM_EPOCHS = 5

def train_and_validate(model, loader, criterion, optimizer, is_training=True):
    """Combined Training and Validation function."""
    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    from tqdm import tqdm
    pbar = tqdm(loader, desc='Training' if is_training else 'Validation')

    for inputs, labels in pbar:
        # نقل Batch للـ GPU
        inputs, labels = inputs.to(device), labels.to(device)

        if is_training:
            optimizer.zero_grad()

        #Forward Pass
        outputs = model(inputs).logits
        loss = criterion(outputs, labels)

        if is_training:
            # Backpropagation
            loss.backward()
            optimizer.step()

        # حساب Accuracy هذه Batch
        _, predicted = torch.max(outputs.data, 1)
        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

        # تحديث قيمة Loss
        running_loss += loss.item() * inputs.size(0)
        pbar.set_postfix({'Loss': loss.item()})

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy

# ==================== Epochs Loop ====================

print(f"\n بدء تدريب ViT لعدد {NUM_EPOCHS} دورات على {device}...")

for epoch in range(NUM_EPOCHS):
    start_time = time.time()

    #Train Phase
    train_loss, train_accuracy = train_and_validate(model, train_loader, criterion, optimizer, is_training=True)

    #Validation Phase
    with torch.no_grad():
        val_loss, val_accuracy = train_and_validate(model, val_loader, criterion, optimizer, is_training=False)

    #  تحديث scheduler
    scheduler.step(val_loss)

    end_time = time.time()

    # Prints Data
    print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ({int(end_time - start_time)}s) ---")
    print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f}")
    print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_accuracy:.4f}")

print("\n انتهى التدريب بنجاح ")



#============================ Testing Data ============================

import torch
import os

# ****************************************************************************
# Testing on Unseen Data
# ****************************************************************************

with torch.no_grad():
    test_loss, test_accuracy = train_and_validate(model, test_loader, criterion, optimizer, is_training=False)

print("\n=============================================")
print(f"  (Test Accuracy): {test_accuracy:.4f}")
print(f"  (Test Loss): {test_loss:.4f}")
print("=============================================")

# ****************************************************************************
# Saving the Model Weights
# ****************************************************************************

# تحديد مسار حفظ Weights على Google Drive
MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'
torch.save(model.state_dict(), MODEL_SAVE_PATH)

print(f"\n تم حفظ أوزان نموذج ViT بنجاح على: {MODEL_SAVE_PATH}")









#=================================== Training and Testing - Cell 5 ==================================


#============================ Training Data 5 ============================

import torch
import time
from tqdm import tqdm
from torch.optim import lr_scheduler

NUM_EPOCHS = 5

def train_and_validate(model, loader, criterion, optimizer, is_training=True):
    """Combined Training and Validation function."""
    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    from tqdm import tqdm
    pbar = tqdm(loader, desc='Training' if is_training else 'Validation')

    for inputs, labels in pbar:
        # نقل Batch للـ GPU
        inputs, labels = inputs.to(device), labels.to(device)

        if is_training:
            optimizer.zero_grad()

        # Forward Pass
        logits = model(inputs)
        loss = criterion(logits, labels)
        if is_training:
            # Backpropagation
            loss.backward()
            optimizer.step()

        _, predicted = torch.max(logits.data, 1)
        total_samples += labels.size(0)
        correct_predictions += (predicted == labels).sum().item()

        # تحديث قيمة Loss
        running_loss += loss.item() * inputs.size(0)
        pbar.set_postfix({'Loss': loss.item()})

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy

# ==================== Epochs Loop ====================

print(f"\n بدء تدريب ViT لعدد {NUM_EPOCHS} دورات على {device}...")

for epoch in range(NUM_EPOCHS):
    start_time = time.time()

    #Train Phase
    train_loss, train_accuracy = train_and_validate(model, train_loader, criterion, optimizer, is_training=True)

    #Validation Phase
    with torch.no_grad():
        val_loss, val_accuracy = train_and_validate(model, val_loader, criterion, optimizer, is_training=False)

    # تحديث scheduler
    scheduler.step(val_loss)

    end_time = time.time()

    # Prints Data
    print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ({int(end_time - start_time)}s) ---")
    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f}")
    print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_accuracy:.4f}")

print("\n انتهى التدريب بنجاح ")



#============================ Testing Data ============================

import torch
import os

# ****************************************************************************
# Testing on Unseen Data
# ****************************************************************************

with torch.no_grad():
    test_loss, test_accuracy = train_and_validate(model, test_loader, criterion, optimizer, is_training=False)

print("\n=============================================")
print(f"  (Test Accuracy): {test_accuracy:.4f}")
print(f"  (Test Loss): {test_loss:.4f}")
print("=============================================")

# ****************************************************************************
# Saving the Model Weights
# ****************************************************************************

# تحديد مسار حفظ Weights على Google Drive
MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'
torch.save(model.state_dict(), MODEL_SAVE_PATH)

print(f"\n تم حفظ أوزان نموذج ViT بنجاح على: {MODEL_SAVE_PATH}")










#=================================== Evaluation ==================================


#===================== Final Evaluation ================

NUM_CLASSES = 31
CLASSES = ['ع', 'ال', 'أ', 'ي', 'ض', 'د', 'ب', 'غ', 'ح', 'ه', 'ج', 'ك', 'خ', 'لا', 'ل', 'م', 'ن', 'ق', 'ر', 'ص', 'س', 'ش', 'ط', 'ت', 'ة', 'ذ', 'ث', 'و', 'ف', 'ظ', 'ز']


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import torch
import os
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm


all_predictions = []
all_true_labels = []
total_test_loss = 0.0
total_samples = 0

model.eval()
with torch.no_grad():

    test_iterator = tqdm(test_loader, desc="Testing Model")

    for inputs, labels in test_iterator:

        inputs = inputs.to(device)
        labels = labels.to(device)

        # Prediction
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        total_test_loss += loss.item() * inputs.size(0)
        total_samples += inputs.size(0)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_true_labels.extend(labels.cpu().numpy())


avg_test_loss = total_test_loss / total_samples

# Accuracy calculation
test_accuracy = np.mean(np.array(all_predictions) == np.array(all_true_labels))

print("\n=============================================")
print(f"  (Test Accuracy): {test_accuracy:.4f}")
print(f"  (Test Loss): {avg_test_loss:.4f}")
print("=============================================")


target_names = CLASSES

# Precision, Recall, F1-Score
print("\n--- Classification Report ---")
print(classification_report(all_true_labels, all_predictions, target_names=target_names, zero_division=0))

# Confusion Matrix
print("\n--- Confusion Matrix  ---")
cm = confusion_matrix(all_true_labels, all_predictions)
print(cm)

# ****************************************************************************
# Saving the Model Weights
# ****************************************************************************

MODEL_SAVE_PATH = '/content/drive/MyDrive/Bayan-Files/Bayan_Project_Final_Model.pth'
torch.save(model.state_dict(), MODEL_SAVE_PATH)

print(f"\n تم حفظ أوزان نموذج ViT بنجاح على: {MODEL_SAVE_PATH}")