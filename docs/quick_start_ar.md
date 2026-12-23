# دليل التشغيل السريع بالعربية

## المتطلبات
- Python 3.10 أو أحدث.
- محرر مثل VS Code.
- اتصال بالإنترنت عند تثبيت المكتبات أول مرة.

## التشغيل على Windows

افتحي PowerShell داخل مجلد المشروع، ثم نفذي:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## تشغيل لوحة الويب

```powershell
python app.py
```

افتحي المتصفح على:

`http://127.0.0.1:5000`

## تدريب النموذج من الطرفية (اختياري)

```powershell
python scripts/train.py train --data data/sample_arabic_sentiment.csv
```

## تجربة التنبؤ من الطرفية

```powershell
python scripts/train.py predict --text "الخدمة ممتازة والتجربة رائعة"
```

## استخدام بياناتك

للتدريب، جهزي ملف CSV يحتوي عمودين بالاسمين `text` و`label`.
من لوحة الويب اختاري «تدريب النموذج» لرفع الملف وإعادة التدريب.

**تنبيه:** ملف العينة المرفق تعليمي وصغير، ولا يصلح لإثبات أداء بحثي. استخدمي Dataset موثقة الترخيص وممثلة للمهمة قبل نشر أي نتائج علمية.
