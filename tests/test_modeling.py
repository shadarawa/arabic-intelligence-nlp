import pandas as pd
from arabic_intelligence.modeling import train_and_evaluate, predict_text


def test_training_and_prediction():
    rows = []
    examples = {
        "positive": [
            "الخدمة ممتازة جدا", "التجربة رائعة ومفيدة", "أنا سعيد بالنتيجة",
            "التطبيق سهل وسريع", "جودة ممتازة وأنصح به", "عمل جميل ومميز",
            "الدعم متعاون وسريع", "المنتج رائع جدا",
        ],
        "negative": [
            "الخدمة سيئة جدا", "التجربة سيئة ومزعجة", "أنا غير راض عن النتيجة",
            "التطبيق بطيء ومعقد", "جودة ضعيفة ولا أنصح به", "عمل سيئ ومخيب",
            "الدعم لا يرد أبدا", "المنتج سيئ جدا",
        ],
    }
    for label, texts in examples.items():
        rows.extend({"text": text, "label": label} for text in texts)
    frame = pd.DataFrame(rows)
    model, metrics, matrix, labels = train_and_evaluate(
        frame, test_size=0.25, run_cross_validation=False
    )
    result = predict_text(model, "الخدمة ممتازة")
    assert result["prediction"] in {"positive", "negative"}
    assert matrix.shape == (2, 2)
    assert metrics["train_rows"] > 0
