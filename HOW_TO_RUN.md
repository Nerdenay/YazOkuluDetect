# HepaRECIST-AI: 4D Longitudinal Abdominal Tümör Takibi ve Otomatik RECIST 1.1 Tedavi Yanıtı Değerlendirme Platformu
## 🚀 Hızlı Başlangıç ve Çalıştırma Rehberi (How-To-Run)

Bu proje, BT (Bilgisayarlı Tomografi) taramalarından 3D organ ve tümör/metastaz tespiti, komşu patoloji ayrımı (Radiomics), çok zamanlı boylamsal lezyon takibi (B-Spline Registration + Hungarian Algorithm) ve RECIST 1.1 standartlarında deterministik tedavi yanıtı analizi sunan uçtan uca otomatik bir onkolojik analiz platformudur.

Proje 2 temel bileşenden oluşmaktadır:
1. **Python FastAPI Backend Sunucusu:** AI modellerini, görüntü işleme ve karar motorunu çalıştırır (`http://127.0.0.1:8000`).
2. **C# WPF Masaüstü Arayüzü (`YazOkuluDetectUI`):** Radyoloğun/kullanıcının DICOM yükleyip tüm analizi görsel olarak takip ettiği modern masaüstü uygulaması.

---

## 📋 Sistem Gereksinimleri

- **İşletim Sistemi:** Windows 10 / 11
- **Python:** Python 3.10 veya üzeri
- **.NET SDK:** .NET 9.0 SDK (C# WPF masaüstü uygulamasını çalıştırmak için)
- *(İsteğe Bağlı)* **Visual Studio 2022** veya **VS Code**

---

## 🛠️ Adım Adım Kurulum ve Çalıştırma

### A) 1. ADIM: Python Backend Sunucusunu Çalıştırma

1. Proje ana klasöründe bir terminal (PowerShell veya Komut İstemi) açın:
   ```powershell
   cd c:\Projects\YazOkuluDetect
   ```

2. Python sanal ortamını (venv) oluşturun (eğer henüz oluşturulmadıysa):
   ```powershell
   python -m venv .venv
   ```

3. Sanal ortamı aktifleştirin:
   ```powershell
   .venv\Scripts\activate
   ```

4. Gerekli Python kütüphanelerini yükleyin:
   ```powershell
   pip install -r requirements.txt
   ```

5. FastAPI backend sunucusunu başlatın:
   ```powershell
   uvicorn main:app --reload
   ```

6. **Doğrulama:** Sunucu başladığında terminalde şu çıktıyı göreceksiniz:
   ```
   INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
   ```
   * Dilerseniz tarayıcınızdan `http://127.0.0.1:8000/docs` adresine giderek Swagger etkileşimli API test arayüzünü inceleyebilirsiniz.

---

### B) 2. ADIM: C# WPF Masaüstü Uygulamasını Çalıştırma

Python sunucusu arka planda çalışırken yeni bir terminal penceresi açın:

#### Yöntem 1: Terminal Üzerinden (En Hızlı Yöntem)
```powershell
cd c:\Projects\YazOkuluDetect
dotnet run --project YazOkuluDetectUI\YazOkuluDetectUI.csproj
```

#### Yöntem 2: Visual Studio ile
1. `YazOkuluDetectUI\YazOkuluDetectUI.csproj` dosyasını Visual Studio 2022 ile açın.
2. Yukarıdaki **Start (Başlat / F5)** butonuna basarak uygulamayı çalıştırın.

---

## 🔬 Uygulamanın Kullanımı ve Test Akışı

Uygulama açıldığında sol üstte **"Python API: Bağlı (http://127.0.0.1:8000)"** yeşil durum yazısını göreceksiniz.

1. **DICOM Klasörü Seçimi:**
   * **"DICOM Klasörü Seç"** butonuna tıklayın ve bilgisayarınızdaki örnek bir DICOM tetkik klasörünü seçin.
   * `fo-dicom` kütüphanesi otomatik olarak **Hasta ID**, **Hasta Adı** ve **Çekim Tarihi** bilgilerini ekrana yansıtacaktır.

2. **Görüntü Ön İşleme (Preprocessing):**
   * **"1. DICOM Ön İşleme"** butonuna tıklayın.
   * Sunucu DICOM serisini ham HU korumalı `int16` NIfTI (`.nii.gz`) formatına dönüştürecektir (klasörde birden fazla seri varsa DICOM başlığı ve kesit anatomisine göre uygun batın serisini seçer). Eğitimle %100 uyum için varsayılan olarak doğal BT çözünürlüğü korunur (HU penceresi yalnızca görselleştirmede uygulanır).

3. **AI Segmentasyon (Lezyon Tespiti):**
   * Model yoksa **\"2. AI Segmentasyon\"** 503 hatası verir (sahte sonuç üretilmez). Test için `/predict-mock` kullanılır.
   * Sunucu 3D lezyon maskesini üretecek, lezyon hacmini ($mm^3$) ve 2D Feret çapını ($mm$) hesaplayacaktır.

4. **RECIST 1.1 Karar Motoru & Raporlama:**
   * **"3. RECIST 1.1 Kararı Al"** butonuna tıklayın.
   * Deterministik kural motoru (Eisenhauer et al., 2009) **CR (Complete Response)**, **PR (Partial Response)**, **SD (Stable Disease)** veya **PD (Progressive Disease)** kararını üretecek ve renkli klinik karar rozetini güncelleyecektir.
   * Sağ taraftaki raporda Türkçe yapılandırılmış klinik karar metni görüntülenecektir.

---

## 📁 Proje Modül Haritası (Akademik İnceleme İçin)

Kod yapısını incelemek isteyenler için ana modüller ve işlevleri:

| Dosya Adı | Sorumluluk / İşlev |
|-----------|--------------------|
| **`preprocess.py`** | DICOM → `int16` NIfTI dönüşümü (ham HU korunur), 1mm³ izotropik resampling. |
| **`series_selector.py`** | DICOM başlığı (`SliceThickness`, `WindowCenter/Width`, `ConvolutionKernel`, açıklama) + 2-kesit anatomi kontrolüyle doğru seriyi seçer. |
| **`dataset_qc.py`** | Organ hacmi QC (`organ_qc`) ve doktorun ITK-SNAP açmadan kontrol edebileceği 3 eksenli önizleme PNG üretici. |
| **`inference.py`** | nnU-Net v2 AI çıkarım motoru. Geçerli model yoksa 503 döner; test için `HEPARECIST_ALLOW_MOCK=1` veya `/predict-mock` kullanılır. |
| **`lesion_geometry.py`** | 3D lezyon voksellerinden RECIST 1.1 uyumlu kesit bazlı aksiyel 2D Feret maksimum çap ve hacim hesabı. |
| **`radiomics_module.py`** | 3D lezyon adayları için 3D Küresellik ($\Psi$) ve HU istatistikleri çıkararak dansite ön-kategorisi verir; her aday `needs_review=True` ile hekime gider. |
| **`matching_engine.py`** | SimpleITK Rigid + B-Spline Deformable Registration ve **Hibrit Hungarian Algorithm** ile 2 zamanlı ($t_0 \leftrightarrow t_1$) lezyon takibi yapar. |
| **`recist_engine.py`** | Eisenhauer et al. (2009) standartlarında tekil deterministik RECIST 1.1 karar motoru (CR/PR/SD/PD, Nadir takibi, aday lezyon güvenlik protokolü). |
| **`visualizer.py`** | Aksiyel 2D kesit, lezyon renklendirme ve 4D yan yana (side-by-side) karşılaştırma paneli üreticisi. |
| **`report_generator.py`** | Deterministik sonuçları standart onkolojik radyoloji raporu formatına dönüştürür (Şablon veya Gemini LLM modu). |
| **`pipeline.py`** | Tüm 6 adımı orkestre eden ana iş akışı motoru (`run_full_pipeline`). |
| **`prepare_training_data.py`** | TotalSegmentator 7 abdominal organ (`--full_quality` 1.5 mm) + manuel lezyon (`Label 8`), varsayılan `strict_qc=True`, `itksnap_labels.txt`, `etiketleme_takip.csv`. |
| **`finalize_dataset.py`** | Doktor etiketlemesi sonrası doğrulama (`uint8`, `0..8`, ITK-SNAP geometri, `bakilmadi` ayrımı), hasta-düzeyi split ve taşınabilir `run_cloud_training.sh`. |
| **`evaluate_model.py`** | Ayrılmış test hastalarında Organ/Lezyon 3D Dice/IoU, lezyon Recall/Precision/FP-per-scan, SOD MAE ve RECIST 1.1 Kappa. |
| **`prepare_nnunet_data.py`** | Herhangi bir NIfTI veri setini nnU-Net v2 formatına dönüştüren ve RunPod GPU eğitim script'ini üreten araç. |
| **`main.py`** | Tüm modülleri dış dünyaya açan FastAPI REST API sunucusu. |
| **`YazOkuluDetectUI/`** | C# WPF masaüstü arayüz projesi (`MainWindow.xaml` ve `MainWindow.xaml.cs`). |

---

## ❓ Sıkça Sorulan Sorular / Sorun Giderme

* **Soru: Model eğitimi henüz yapılmadı mı?**
  * **Cevap:** Gerçek analiz için eğitilmiş nnU-Net gerekir. Model yoksa `/predict`, `/pipeline`, `/pipeline-single` **503** döner; sahte sonuç üretilmez. Yalnızca test için `/predict-mock` veya `HEPARECIST_ALLOW_MOCK=1` kullanın (sonuç `is_mock=true` işaretlenir). `models/` altına `nnUNet_results` içindeki trainer klasörünün **tamamı** (`plans.json`, `dataset.json`, `fold_X/checkpoint_final.pth`) kopyalanmalıdır; yalnızca `.pth` dosyası yeterli değildir.
* **Soru: Eğitim verisi hazırlarken yanlış seri (toraks/0.625 mm) seçiliyor.**
  * **Cevap:** Seri artık DICOM başlıklarından seçilir. Önce `python prepare_training_data.py --dicom_root ... --output_dir ... --list_series` ile seçimi ve gerekçeleri görün; yanlış vaka için `--series_override` kullanın. Çıktı klasöründeki `qc_report.csv` ve `qc_previews/` doktorun hızlı kontrolü içindir.
* **Soru: Testleri nasıl çalıştırırım?**
  * **Cevap:** `pip install pytest` sonra `python -m pytest tests`.
* **Soru: `dotnet` komutu bulunamadı hatası alıyorum.**
  * **Cevap:** Bilgisayarınızda .NET 9.0 SDK yüklü olduğundan emin olun veya projeyi doğrudan Visual Studio 2022 ile açıp F5'e basın.

---

## 🏆 Sistem İyileştirmeleri ve Kritik Mühendislik Çözümleri

* **`recist_engine.py`:** `main.py` ve `pipeline.py`'ın ayrı kurallar işletmesi riski ortadan kaldırıldı; Eisenhauer et al. (2009) kuralları tek bir deterministik motorda toplandı. Nadir SOD takibi ve radyolog tarafından onaylanmamış aday yeni lezyonlar için geçici (provisional) karar mekanizması kuruldu.
* **`lesion_geometry.py`:** Hacimsel elipsoid tahmini yerine, RECIST 1.1'in gerektirdiği gibi her aksiyel kesiti tarayarak 2D düzlemdeki gerçek en uzun Feret çapını hesaplayan geometrik motor geliştirildi.
* **`visualizer.py`:** Karaciğer konturunu arka plana çizip lezyon odaklarını radyomik sınıflarına göre (Kırmızı: Malign, Mavi: Kist, Sarı: Vasküler, Turuncu: İnceleme) renklendiren 2D aksiyel ve 4D karşılaştırma görselleştiricisi eklendi.
* **`prepare_training_data.py`:** TotalSegmentator'ın 7 abdominal organı (Labels 1-7) ve kullanıcının etiketleyeceği lezyonların (Label 8) çakışması çözüldü. Toraks ve Abdomen serileri ayrıştırıldı (`_abd`, `_thorax`). Google Drive FUSE kopmalarına karşı `is_drive_connected` bekçisi ve glibc `malloc_trim` ile RAM sızıntısı önleyicisi eklendi.
* **`preprocess.py`:** SimpleITK GDCM motoruyla yönelim (LPS/RAS) ve koordinat kayıpları giderildi. nnU-Net ve TotalSegmentator'ın ihtiyacı olan Ham Hounsfield Unit (-1000 / +1000 HU) değerleri korundu.
* **`matching_engine.py`:** B-Spline registration dönüşüm matrisi (`composite_transform`) baseline maskesine Nearest Neighbor ile uygulandı; organ kaymalarından doğan sahte "Yeni Lezyon" tespiti engellendi ve RECIST 1.1 aksiyel 2D Feret çapı devreye alındı.
* **`radiomics_module.py`:** Analiz alanı sadece Label 8'e sınırlandı. Sıvı kistleri tümör nekrozundan ayıran 3D Küresellik (Sphericity $\Psi$) formülü eklendi.
* **`inference.py`:** `truncated_output` ile dosya uzantı hatası (`.nii.gz.nii.gz`) çözüldü ve Colab T4'te CUDA OOM (Out-of-Memory) riskini bitiren RAM/VRAM dengesi kuruldu.
* **`main.py` & `pipeline.py`:** Nadir (tedavi süresince görülen en küçük SOD) takibi ve çift resampling kaynaklı I/O darboğazları ortadan kaldırıldı.
* **`report_generator.py`:** Düzce Üniversitesi resmi onkolojik rapor formatı kuruldu ve `temperature=0.0` ile sıfır halüsinasyon garantisi verildi.
* **`prepare_nnunet_data.py`:** `Dataset001_AbdominalTumor` çok sınıflı şeması ve 5-Fold bulut eğitim otomasyonu entegre edildi.