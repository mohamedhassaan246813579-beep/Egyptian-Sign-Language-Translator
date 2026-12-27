#=================================== Data Collection ==================================

# تثبيت مكتبة Kaggle
!pip install kaggle

# ربط Google Drive ببيئة Colab
from google.colab import drive
# Drive لضمان الاتصال
drive.mount('/content/drive', force_remount=True)
print("\n تم إعادة ربط Google Drive بنجاح.")

#******************************************************

# تفعيل Kaggle API
!mkdir -p ~/.kaggle
!cp /content/drive/MyDrive/kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
print(" تم تفعيل API Kaggle بنجاح.")

#******************************************************

#تحديد مسار التخزين وبدء التحميل
ARSL_DATA_DIR = "/content/drive/MyDrive/ArSL_AASL"
!mkdir -p "$ARSL_DATA_DIR"

print("\n⬇ جاري تحميل مجموعة بيانات لغة الإشارة العربية (AASL) من Kaggle ...")

# أمر التحميل الفعلي للمجموعة (7,857 صورة)
!kaggle datasets download -d muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset -p "$ARSL_DATA_DIR" --unzip

print("\nانتهت عملية التحميل.")





#=================================== Data Analysis ==================================


import os
import pandas as pd
import matplotlib.pyplot as plt

# تحديد المسار الذي تم فك الضغط فيه
BASE_DIR = "/content/drive/MyDrive/ArSL_AASL"
DATA_PATH = os.path.join(BASE_DIR, 'RGB ArSL dataset')

#عمل قاموس لتخزين البيانات بعدعدها
class_counts = {}
total_images = 0

#  اللف والعد على المجلدات (كل مجلد يمثل حرف)
for class_name in os.listdir(DATA_PATH):
    folder_path = os.path.join(DATA_PATH, class_name)

    # التأكد من أنه مجلد يحتوي على صور
    if os.path.isdir(folder_path):
        num_images = len(os.listdir(folder_path))
        class_counts[class_name] = num_images
        total_images += num_images


#*************** Organize Class Balance DataFrame ***************

# 3. تنظيم النتائج في جدول (DataFrame)
df_counts = pd.DataFrame(list(class_counts.items()), columns=['Arabic_Letter', 'Count'])
df_counts = df_counts.sort_values(by='Count', ascending=False).reset_index(drop=True)

print(f" اجمالي عدد الصور: {total_images} صورة في {len(class_counts)} فئة (حرف عربي)")
print("\n جدول توزيع الصور :")
# عرض الجدول بالكامل
print(df_counts.to_string())

#*************** Visualization ***************

# الرسم البياني (Visualization)
plt.figure(figsize=(18, 7))
plt.bar(df_counts['Arabic_Letter'], df_counts['Count'], color='#D81B60')
plt.title('AASL Dataset Class Imbalance Analysis', fontsize=16, pad=20)
plt.xlabel('Class (Letter)', fontsize=14)
plt.ylabel('Image Count', fontsize=14)
plt.xticks(rotation=60, ha='right', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()



#=================================== Data Spliting ==================================


#======================= عملية split =======================

import splitfolders
import os

#تحديد pathes
ARSL_DATA_DIR = "/content/drive/MyDrive/ArSL_AASL"
DataBase_in = os.path.join(ARSL_DATA_DIR, 'RGB ArSL dataset')
ProcessedData_out = '/content/drive/MyDrive/Bayan_Project_Final_Split'

# Spliting process
RATIO_TUPLE = (0.8, 0.1, 0.1)
SEED_VALUE = 42

splitfolders.ratio (
    input=DataBase_in,
    output=ProcessedData_out,
    seed=SEED_VALUE,
    ratio=RATIO_TUPLE,
    group_prefix=None,
    move=False
)

print(f"   تم إنشاء Folders Train/Val/Test في: {ProcessedData_out}")




