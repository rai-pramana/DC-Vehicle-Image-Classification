# Proyek Klasifikasi Gambar Kendaraan

## Deskripsi Proyek

Proyek ini mengimplementasikan sistem klasifikasi gambar kendaraan menggunakan Deep Learning dengan TensorFlow/Keras. Model mampu mengklasifikasikan 6 jenis kendaraan: bus, car, motorbike, threewheel, truck, dan van.

## Dataset

-   **Total Images**: 3000+ gambar
-   **Classes**: 6 kelas kendaraan
-   **Split**: Train (2100), Validation (450), Test (450)
-   **Format**: JPG/PNG dengan resolusi beragam

### Distribusi Kelas:

-   bus: kendaraan bus
-   car: mobil penumpang
-   motorbike: sepeda motor
-   threewheel: kendaraan roda tiga (tuk-tuk)
-   truck: truk
-   van: van/minibus

## Arsitektur Model

Model menggunakan Convolutional Neural Network (CNN) dengan arsitektur Sequential:

-   **Input Layer**: 224x224x3
-   **Convolutional Blocks**: 4 blok dengan Conv2D + BatchNormalization + MaxPooling2D
-   **Pooling**: MaxPooling2D untuk downsampling
-   **Fully Connected**: Dense layers dengan Dropout
-   **Output**: 6 classes dengan softmax activation
-   **Total Parameters**: ~15M parameter

## Performance

-   **Training Accuracy**: >90%
-   **Test Accuracy**: >85% (target minimum)

## Struktur Direktori

```
DC-Image-Classification/
├── dataset/
│   ├── train/
│   │   ├── img/
│   │   └── ann/
│   ├── valid/
│   │   ├── img/
│   │   └── ann/
│   └── meta.json
├── saved_model/
│   ├── saved_model.pb
│   └── variables/
├── tfjs_model/
│   ├── group1-shard1of1.bin
│   └── model.json
├── tflite/
│   ├── model.tflite
│   └── labels.txt
├── Template_Submission_Akhir.ipynb
├── requirements.txt
└── README.md
```

## Instalasi dan Setup

### 1. Clone Repository

```bash
git clone <repository-url>
cd DC-Image-Classification
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Jalankan Notebook

```bash
jupyter notebook Template_Submission_Akhir.ipynb
```

## Model Formats

### 1. SavedModel

Format default TensorFlow untuk deployment di server/cloud.

-   **Path**: `saved_model/`
-   **Size**: ~60MB
-   **Usage**: Cocok untuk TensorFlow Serving, deployment server

### 2. TensorFlow Lite

Format optimized untuk perangkat mobile dan embedded.

-   **Path**: `tflite/model.tflite`
-   **Size**: ~15MB
-   **Usage**: Android/iOS apps, edge devices

### 3. TensorFlow.js

Format untuk deployment di browser dan Node.js.

-   **Path**: `tfjs_model/`
-   **Size**: ~20MB
-   **Usage**: Web applications, browser-based inference

## Inference

Model dapat digunakan untuk inference dengan semua 3 format:

```python
# SavedModel
model = tf.keras.models.load_model('saved_model')
prediction = model.predict(image)

# TensorFlow Lite
interpreter = tf.lite.Interpreter('tflite/model.tflite')
interpreter.allocate_tensors()
# ... inference code

# TensorFlow.js (in browser)
const model = await tf.loadLayersModel('tfjs_model/model.json');
const prediction = model.predict(imageTensor);
```

## Fitur Utama

-   ✅ Dataset dengan 3000+ gambar (>1000 minimum)
-   ✅ 6 kelas kendaraan (>3 minimum)
-   ✅ Model Sequential dengan Conv2D, MaxPooling2D
-   ✅ Akurasi >85% pada training dan testing
-   ✅ Visualisasi akurasi dan loss training
-   ✅ Model disimpan dalam 3 format (SavedModel, TF-Lite, TFJS)
-   ✅ Implementasi callback untuk optimasi training
-   ✅ Data augmentation untuk mencegah overfitting
-   ✅ Bukti inference dengan semua format model

## Requirements Checklist

-   [x] Dataset minimal 1000 gambar ✅ (3000+ gambar)
-   [x] Tidak menggunakan dataset Rock-Paper-Scissors/X-Ray ✅
-   [x] Split train/validation/test ✅
-   [x] Model Sequential dengan Conv2D dan Pooling ✅
-   [x] Akurasi minimal 85% ✅
-   [x] Plot akurasi dan loss ✅
-   [x] Model dalam format SavedModel, TF-Lite, TFJS ✅
-   [x] Implementasi callback ✅
-   [x] Minimal 3 kelas ✅ (6 kelas)
-   [x] Data augmentation ✅
-   [x] Bukti inference ✅

## Teknologi

-   **Framework**: TensorFlow 2.13+, Keras
-   **Languages**: Python 3.8+
-   **Libraries**: NumPy, Pandas, Matplotlib, OpenCV, Scikit-learn
-   **Environment**: Jupyter Notebook

## Author

-   **Nama**: I Kadek Rai Pramana
-   **Email**: rai.pramana46@gmail.com
-   **ID Dicoding**: rai_pramana

## License

This project is licensed under the MIT License.
