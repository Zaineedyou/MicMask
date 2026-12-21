# MicMask

**Pengubah suara AI real-time native untuk Android**

Bahasa Indonesia | [English](README.en.md)

![MicMask](docs/screenshots/banner.png)

[![Release](https://img.shields.io/github/v/release/Taocrypt/MicMask?label=release)](https://github.com/Taocrypt/MicMask/releases/latest)
[![License](https://img.shields.io/github/license/Taocrypt/MicMask)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Taocrypt/MicMask?style=flat)](https://github.com/Taocrypt/MicMask/stargazers)

MicMask mengubah suara Anda menjadi suara lain secara real-time langsung di ponsel, lalu menyalurkannya ke mikrofon aplikasi seperti QQ, WeChat, dan game. Orang lain akan mendengar suara yang sudah diubah.

## Mengapa memilih MicMask

- **Tidak perlu root**: menggunakan [Shizuku](https://shizuku.rikka.app/) untuk mengakses mikrofon sebagai pengguna shell, sehingga dapat digunakan di ponsel biasa.
- **Tanpa mesin virtual atau aplikasi kloning**: aplikasi tujuan dipasang dan dibuka seperti biasa. Anda tidak perlu menjalankannya di mesin virtual atau ruang aplikasi ganda.
- **Pemrosesan AI lokal**: konversi suara RVC dijalankan di CPU ponsel melalui ONNX Runtime. Rekaman tidak pernah diunggah.
- **Latensi rendah**: sekitar 300 ms dari ujung ke ujung, berdasarkan pengujian pada Snapdragon 8 Gen 3 dengan mode Standar.
- **Gratis dan sumber terbuka**: berlisensi GPL-3.0, tanpa langganan atau pembelian dalam aplikasi.

## Fitur

- **Pengubah suara AI real-time**: tersedia mode Standar 0,3 detik dan Hemat daya 0,5 detik. Aplikasi memilih mode berdasarkan pengujian kinerja dan otomatis beralih ke mode lebih ringan jika ponsel tidak mampu mengimbanginya. Anda dapat mengatur pergeseran nada, rasio indeks, ambang senyap, jumlah thread, penggunaan inti CPU besar, dan parameter lainnya. Suara dapat diganti saat fitur berjalan.
- **Akselerasi inferensi (sejak beta 2.1)**: backend vocoder dapat menggunakan ORT, NEON fp16, atau NPU Snapdragon. HuBERT juga dapat dijalankan di NPU. Saat pertama kali digunakan, runtime NPU diunduh dari repositori Maven resmi setelah Anda menyetujuinya. Runtime tidak disertakan dalam APK.
- **Uji kinerja sekali ketuk**: mengukur ponsel dan memilih vocoder, backend HuBERT, serta jumlah thread fitur dan sintesis yang paling cepat.
- **Penyesuaian suara (eksperimental)**: volume mengikuti dinamika suara asli, formant mengubah kesan tebal atau tipis tanpa mengubah nada, dan penguncian fase mengurangi bunyi klik halus di batas blok audio.
- **Impor suara**: unduh dengan sekali ketuk dari repositori model komunitas. Anda juga dapat mengimpor berkas RVC `.pth` dan `.index` langsung di ponsel untuk dikonversi dan dikuantisasi, serta menggunakan ONNX hasil ekspor w-okada.
- **Cakupan aplikasi**: aplikasi otomatis mendeteksi aplikasi yang sedang merekam atau Anda dapat menentukan aplikasi tujuan secara manual.
- **Pengubah suara biasa**: ubah nada dengan latensi rendah dan gunakan efek suara. Tersedia preset seperti suara pria menjadi wanita, suara anak perempuan, wanita dewasa, pria dewasa, dan robot. Preset buatan sendiri dapat dibagikan dengan kode.
- **Kartu suara virtual**: preset suasana, ruang, dinamika, equalizer, dan efek lainnya.
- **Efek suara ke mikrofon**: efek suara CC0 tersedia di dalam aplikasi. Anda dapat membuat, mengimpor, dan membagikan paket suara `.mim3`.
- **Pengubah suara dari berkas**: konversi seluruh audio dengan kualitas tinggi. Audio panjang dibagi otomatis dan hasilnya dapat diekspor atau langsung dikirim ke mikrofon.
- **Teks ke ucapan**: sintesis suara Mandarin secara lokal dengan GPT-SoVITS.
- **Jendela mengambang**: ganti mode dan preset serta lihat kinerja saat bermain game atau mengobrol.
- **Mode biasa**: jika Shizuku tidak tersedia, aplikasi menggunakan metode rekam dan putar melalui speaker.
- **Pembaruan dalam aplikasi**: perbarui dari GitHub Releases. Tautan unduhan alternatif di Tiongkok daratan dipilih secara otomatis.
- **Panduan penggunaan**: buka **Setelan → Lainnya → Panduan penggunaan** di aplikasi. Panduan terbaru diambil melalui internet.

## Tangkapan layar

<p align="center">
<img src="docs/screenshots/store/01.png" width="30%"> <img src="docs/screenshots/store/02.png" width="30%"> <img src="docs/screenshots/store/03.png" width="30%">
<img src="docs/screenshots/store/04.png" width="30%"> <img src="docs/screenshots/store/05.png" width="30%"> <img src="docs/screenshots/store/06.png" width="30%">
</p>

Gambar promosi dibuat dengan [NimoteShot](https://github.com/mobiledevloperlab/nimoteshot) menggunakan tangkapan layar dari perangkat (`docs/screenshots/01–06.png`).

## Unduhan

Unduh `MicMask-<versi>-android-arm64-v8a.apk` dari [GitHub Releases](https://github.com/Taocrypt/MicMask/releases/latest). Jika MicMask sudah terpasang, perbarui langsung dari aplikasi melalui **Setelan → Lainnya → Tentang MicMask → Periksa pembaruan**.

## Mulai cepat

1. **Pasang MicMask**, baca dan setujui pemberitahuan penggunaan saat pertama kali dibuka, lalu izinkan akses mikrofon.
2. **Pasang dan jalankan Shizuku**. Di Android 11 atau yang lebih baru, Shizuku dapat dijalankan melalui Debug nirkabel tanpa komputer atau root. Di MicMask, pilih **Setelan → Mode operasi → Mode Shizuku**, lalu berikan izin.
3. **Dapatkan model suara**: tambahkan repositori tepercaya di **Setelan → Repositori model**, lalu unduh model. Anda juga dapat membuka **Pengubah suara → Pengubah suara AI** dan mengetuk **Impor model** untuk mengimpor berkas `.pth` dan `.index`.
4. **Mulai mengubah suara**: pilih model suara, atur pergeseran nada (suara pria menjadi wanita: +12), lalu ketuk **Mulai**.
5. **Buka QQ, WeChat, atau game** dan gunakan obrolan suara seperti biasa. Gunakan headphone dan aktifkan **Monitor langsung** untuk mendengar suara Anda yang sudah diubah.

Petunjuk rinci, penjelasan parameter, dan pemecahan masalah tersedia di **[panduan penggunaan](docs/manual.md)**.

## Persyaratan sistem

| Komponen | Persyaratan |
| --- | --- |
| Android | Versi 8.0 atau lebih baru. Mode injeksi Shizuku memerlukan Android 10 atau lebih baru. |
| Arsitektur | Hanya arm64-v8a |
| Prosesor | Diuji pada Snapdragon 8 Gen 3 dan Dimensity 9400 / 9500. Pada ponsel kelas menengah, gunakan mode Hemat daya 0,5 detik. Akselerasi NPU tersedia di platform Snapdragon dan Dimensity. |
| Lainnya | Injeksi real-time memerlukan Shizuku. Headphone disarankan. |

## Batasan yang diketahui

- Latensi sekitar 300 ms dari ujung ke ujung diukur pada Snapdragon 8 Gen 3 dengan mode Standar. Dengan NPU aktif, Dimensity 9400 / 9500 memiliki latensi sekelas Snapdragon 8 Gen 3. Latensi yang ditampilkan di status aplikasi sekitar 610–690 ms; lihat bagian NPU di bawah. Ponsel lain mungkin memiliki latensi lebih tinggi. Jika kinerja tidak memadai, aplikasi otomatis beralih ke mode Hemat daya.
- Model terkuantisasi memiliki penurunan kualitas suara dibandingkan model versi desktop.
- Penggunaan speaker dapat menimbulkan dengung. Gunakan headphone.
- Kebijakan audio sistem pada beberapa ponsel tidak mendukung injeksi, sehingga pengubahan suara real-time tidak tersedia. Anda masih dapat menggunakan Mode biasa untuk merekam dan memutar suara.
- Mode biasa memutar suara melalui speaker, sehingga lawan bicara mungkin juga mendengar suara asli.
- Shizuku yang dijalankan melalui Debug nirkabel harus dijalankan kembali setelah ponsel dimulai ulang.

Baca bagian [Pertanyaan umum dan pemecahan masalah](docs/manual.md#常见问题与排查) di panduan untuk informasi lainnya.

## Model suara

MicMask **tidak menyertakan model suara apa pun**. Masukkan alamat repositori di **Setelan → Repositori model**. Alamat dapat berupa tautan `models.json` atau repositori GitHub maupun CNB. Anda juga dapat mengimpor model lokal dari halaman Pengubah suara AI. Gunakan hanya suara Anda sendiri atau model yang penggunaannya telah Anda izinkan.

## NPU dan akselerasi inferensi

Sejak beta 2.1, pengubahan suara AI real-time dapat memindahkan sebagian proses inferensi ke NPU Snapdragon (QNN HTP). Sejak 2.1.4-alpha.7, NPU Dimensity juga didukung; rinciannya ada di bagian ini.

- **Vocoder**: Otomatis, ORT, NEON fp16, atau NPU. Mode Otomatis menguji beberapa opsi dan memilih yang tercepat. NEON fp16 memerlukan instruksi presisi setengah ARMv8.2.
- **HuBERT di NPU**: tersedia sebagai pengaturan terpisah. Saat pertama kali digunakan, model ditulis ulang dan dikompilasi di perangkat. Jika tidak lebih cepat atau verifikasi gagal, aplikasi tetap menggunakan CPU.
- **Komponen NPU**: runtime QNN Qualcomm menggunakan lisensi Qualcomm sendiri. Runtime ini bukan bagian dari kode sumber terbuka MicMask dan tidak disertakan dalam APK atau repositori. Saat diaktifkan pertama kali, paket resmi diunduh dari Maven Central atau cerminnya di Tiongkok daratan setelah Anda menyetujuinya. Setiap paket diverifikasi.
- Platform Snapdragon yang didukung dicocokkan secara otomatis dengan versi HTP berdasarkan SoC (V68–V81).
- **Dimensity** (Android 12 atau lebih baru, masih diuji): vocoder, HuBERT, dan ekstraksi nada (RMVPE) dapat menggunakan NPU Dimensity melalui Google LiteRT dan NPU MediaTek. Dengan semuanya aktif, latensi status aplikasi yang diukur adalah 688 ms di latar depan dan 666 ms di latar belakang pada OnePlus (Dimensity 9400, MT6991), serta 682 ms dan 668 ms pada Xiaomi (Dimensity 9500, MT6993). Hasil ini sekelas vivo X100 (Snapdragon 8 Gen 3), yaitu 610–646 ms di latar depan dan 618–637 ms di latar belakang. Sebelum NPU diaktifkan, latensi latar depan pada kedua ponsel Dimensity tersebut masing-masing 827–986 ms dan 857 ms. NPU pada Dimensity 9300 atau model yang lebih lama belum diuji. NNAPI dan WebGPU terukur lebih lambat daripada CPU pada keluarga Dimensity 9300, sehingga tidak digunakan. Chip lainnya hanya menggunakan CPU.
- Jika terjadi kesalahan atau verifikasi gagal, aplikasi otomatis kembali ke jalur CPU agar audio tetap berjalan.

Hasil pengujian tiap perangkat, log, dan skrip konversi tersedia di [testapps/perftest/results](testapps/perftest/results/README.md). Patokan latensi: sekitar 300 ms dari ujung ke ujung pada Snapdragon 8 Gen 3 dengan mode Standar. Latensi status aplikasi sekitar 610–690 ms pada Snapdragon 8 Gen 3 dan Dimensity 9400 / 9500 saat NPU aktif. Untuk ponsel lain, gunakan hasil pengujian kinerja perangkat Anda.

## Membangun dari kode sumber

```sh
./gradlew :app:assembleDebug
```

Memerlukan JDK 17 dan Android SDK (`compileSdk 37`). Penandatanganan rilis diberikan melalui `-PsigningProps=signing.properties` (`storeFile`, `storePassword`, `keyAlias`, dan `keyPassword`). Jangan simpan berkas penandatanganan di repositori.

Saat tag `v<nomor versi>` dipush, GitHub Actions akan membangun aplikasi dan menerbitkan Release secara otomatis. Catatan rilis diambil dari [CHANGELOG.md](CHANGELOG.md). Panduan di dalam aplikasi dibuat saat proses build dari `docs/manual.md`; cukup pelihara berkas tersebut.

## Dukungan dan komunitas

- **Dukungan**: MicMask sepenuhnya gratis dan sumber terbuka. Jika Anda menyukainya, dukung proyek ini melalui [Afdian](https://afdian.com/a/taocrypt). Nama pendukung akan ditampilkan di halaman apresiasi dalam aplikasi. Selama masa dukungan, promosi tidak ditampilkan di aplikasi.
- **Grup QQ**: 780988679
- **Masukan**: laporkan melalui [GitHub Issues](https://github.com/Taocrypt/MicMask/issues), atau buka **Tentang MicMask → Komunitas dan masukan → Laporkan masalah** di aplikasi. Anda dapat melampirkan log.

## Ucapan terima kasih

Proyek berikut dikelompokkan berdasarkan fungsinya, seperti pada **Tentang → Referensi** di aplikasi.

**Pengubahan suara real-time**
- [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI): konversi suara Retrieval-based Voice Conversion
- [atri-vc](https://github.com/spider996/atri-vc): titik awal proyek ini dan implementasi RVC real-time untuk Android
- [mobile-rvc](https://github.com/nasuiyile/mobile-rvc): referensi untuk pengubahan suara real-time di ponsel. Kernel vocoder NEON fp16 native diadaptasi dari proyek ini. Parameter volume mengikuti suara, pergeseran formant, dan penguncian fase juga merujuk pada implementasinya (MIT; lihat NOTICE.md).
- [RVC-Android](https://github.com/ouor/RVC-Android): referensi inferensi RVC di Android

**Pengubahan suara berbasis identitas suara**
- [MeanVC2](https://github.com/ASLP-lab/MeanVC2): mesin eksperimental untuk konversi suara streaming zero-shot berbasis identitas suara (ASLP-lab; kode dan bobot Apache-2.0). Model diunduh sesuai permintaan.
- [MeanVC2-ONNX](https://github.com/kiarina/meanvc2_onnx): ekspor ONNX MeanVC2 (kiarina, Apache-2.0). Inferensi streaming dan ekstraksi identitas suara MeanVC2 di MicMask diadaptasi baris demi baris dari `meanvc2_onnx`.
- [Vocos](https://github.com/gemelo-ai/vocos): vocoder yang digunakan MeanVC2 (Hak Cipta (c) 2023 Charactr Inc., MIT)
- [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm): model representasi ucapan WavLM-Large yang digunakan encoder pembicara (Hak Cipta (c) Microsoft Corporation, MIT)
- [Encoder pembicara (UniSpeech)](https://github.com/microsoft/UniSpeech/tree/main/downstreams/speaker_verification): model verifikasi pembicara WavLM-Large + ECAPA-TDNN untuk ekstraksi suara (Microsoft, CC BY-SA 3.0; diekspor ke ONNX dan dikuantisasi int8 oleh kiarina). Model diunduh sesuai permintaan dan tidak disertakan dalam APK.

**Teks ke ucapan**
- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS): sintesis teks ke ucapan

**Ekstraksi nada dan pemrosesan suara**
- [FCPE](https://github.com/CNChTu/FCPE): model ekstraksi nada cepat opsional (MIT), dikonversi ke ONNX dan dikuantisasi oleh MicMask, diunduh sesuai permintaan
- [Alkove](https://github.com/alkove-ai/alkove): fokus suara opsional untuk mengekstrak suara pembicara tertentu di perangkat (Apache-2.0). Pustaka native disertakan dalam APK, sedangkan model diunduh sesuai permintaan.

**Runtime inferensi**
- [LiteRT](https://github.com/google-ai-edge/LiteRT): mesin inferensi Google di perangkat (Apache-2.0); vocoder NPU Dimensity yang masih diuji menggunakannya untuk berjalan di NPU MediaTek
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): mesin inferensi di perangkat

**Izin sistem dan injeksi**
- [Shizuku](https://github.com/RikkaApps/Shizuku): mendapatkan izin shell tanpa root

**Komponen antarmuka**
- [Haze](https://github.com/chrisbanes/haze): efek buram pada bilah kaca lembut, bilah atas, dan panel tarik-turun (Apache-2.0)
- [Miuix](https://github.com/compose-miuix-ui/miuix): pustaka komponen antarmuka. Sudut dengan kelengkungan kontinu menggunakan `miuix-squircle` (Apache-2.0).
- [NetPilot](https://github.com/katiusu/NetPilot): referensi desain untuk bilah atas buram, tombol kembali bergaya kaca, bilah bawah kaca lembut, bilah sisi layar lebar, menu tarik-turun, animasi pegas tombol, dan penonaktifan efek buram saat penghemat baterai aktif (Apache-2.0; beberapa parameter diadaptasi, lihat NOTICE.md).

Pemberitahuan untuk proyek upstream dan pihak ketiga tersedia di [NOTICE.md](NOTICE.md).

## Penafian

- Proyek ini hanya untuk pembelajaran dan hiburan. Dilarang menggunakannya untuk menyamar sebagai orang lain, menipu, melecehkan, atau melakukan tindakan ilegal. Pengguna bertanggung jawab atas penggunaannya.
- Dapatkan izin dari pemegang hak sebelum menggunakan model suara orang lain. Penggunaan suara orang nyata atau karakter dapat berdampak pada hak pihak lain. Beri label pada konten sintetis jika diwajibkan oleh hukum.
- Keterangan ini merupakan pengingat penggunaan, bukan nasihat hukum.

## Lisensi

[GPL-3.0](LICENSE). Pemberitahuan untuk proyek upstream dan pihak ketiga tersedia di [NOTICE.md](NOTICE.md).

Pengumuman, rekomendasi, masukan, dan statistik anonim opsional menggunakan Beacon SDK (MIT; lihat [beacon/LICENSE](beacon/LICENSE)). Fitur tersebut otomatis dinonaktifkan pada kode sumber atau build lokal yang tidak menyertakan alamat backend.
