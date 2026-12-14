# Hand Motion Tracker

Web kamerası üzerinden el hareketlerini takip edip ekrana çizim yapmaya ve 3B prizmalar eklemeye yarayan bir Python projesi. OpenCV, MediaPipe ve NumPy ile geliştirdim.

https://github.com/user-attachments/assets/c7e90b55-09ff-4f97-992d-b8ce36c29955

## Kontroller

| Hareket / Tuş | İşlev |
| :--- | :--- |
| 1 parmak (işaret) | Ekrana serbest çizim yapar |
| 3 parmak (kısa süre sabit) | 3B üçgen prizma ekler |
| 4 parmak (kısa süre sabit) | 3B kare prizma ekler |
| İşaret parmağıyla dairesel hareket | Prizmaları döndürür ve kıvılcım çıkarır |
| 5 parmak (açık el) | Ekrandaki her şeyi dağıtarak temizler |
| `h` | El iskeletini ve üstteki yazıları gizler / açar |
| `c` | Ekranı direkt temizler |
| `q` | Çıkış |

Prizma eklerken parmakların açıklığı boyutu, bileğin eğimi ise açıyı belirler.

## Dosya Yapısı

- `main.py` — Kamera akışı, hareket geçişleri ve ana döngü. Çizimlerdeki titremeyi azaltmak için hıza duyarlı EMA yumuşatması kullanılıyor.
- `hand_detector.py` — MediaPipe ile el eklemlerini takip edip açık parmakları tespit ediyor.
- `shapes.py` — 3B prizmaların perspektif çizimi ve normal çizimle karıştırma hareketini açısal hız üzerinden ayıran `StirTracker` burada.
- `effects.py` — Renk geçişleri, temizleme sırasındaki tozlaşma ve dönme anındaki kıvılcım efektleri.

## Kurulum

```bash
git clone [https://github.com/zeynepbeyzaokcs/hand-motion-tracker.git](https://github.com/zeynepbeyzaokcs/hand-motion-tracker.git)
cd hand-motion-tracker
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```
