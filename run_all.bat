@echo off
REM ==========================================================================
REM  Pipeline lengkap (Windows). Double-click file ini, atau jalankan di cmd:
REM      run_all.bat
REM
REM  Kebutuhan:
REM    - Python 3.10+  (centang "Add python.exe to PATH" waktu install)
REM    - Node.js (untuk npm, mengunduh font tulisan tangan)
REM    - pip install torch scikit-image scipy pillow fonttools brotli numpy
REM
REM  Struktur folder (semua script .py ada di folder yang sama dengan file ini):
REM    data\latih\   <- ekstrak data_latih.zip    (train\, train_labels.csv)
REM    data\val\     <- ekstrak data_validasi.zip (test\, sample_submission.csv)
REM    data\test\    <- ekstrak data_test.zip     (test\, sample_submission.csv)
REM
REM  Font CJK sistem: otomatis diambil dari C:\Windows\Fonts (Microsoft YaHei,
REM  SimSun, SimHei, KaiTi, dll). Untuk hasil yang persis sama dengan submission
REM  asli, taruh NotoSansCJK-*.ttc, NotoSerifCJK-*.ttc dan wqy-zenhei.ttc di
REM  folder sysfonts\ (opsional).
REM ==========================================================================
setlocal
cd /d "%~dp0"

if not exist fonts\node_modules (
    echo [1/9] Mengunduh font tulisan tangan dari npm ...
    if not exist fonts mkdir fonts
    pushd fonts
    call npm init -y >nul || goto :error
    call npm i @fontsource/liu-jian-mao-cao @fontsource/zhi-mang-xing @fontsource/ma-shan-zheng @fontsource/long-cang @fontsource/zcool-kuaile @fontsource/zcool-xiaowei @fontsource/zcool-qingke-huangyou lxgw-wenkai-webfont @fontsource/noto-serif-tc @fontsource/noto-sans-tc || goto :error
    popd
)

echo [2/9] Font CJK sistem
python sysfonts.py || goto :error
echo [3/9] Membaca data latih, validasi, test
python prep.py || goto :error
echo [4/9] Data sintetis: font cetak
python synth.py || goto :error
echo [5/9] Konversi font tulisan tangan
python collect_fonts.py || goto :error
echo [6/9] Data sintetis: font tulisan tangan
python synth_hw.py || goto :error
echo [7/9] Data sintetis: varian bai dan si
python synth_var.py || goto :error
echo [8/9] Training model m5 (lama, bisa 30-90 menit di CPU)
python train.py --epochs 15 --synth 0.5 --synth2 0.6 --synth3 0.4 --skel 1 --seed 7 --out m5 || goto :error
echo [9/9] Membuat file submission
python submit.py submission_validasi.zip val_ probs_m5.npy || goto :error
python submit.py submission_test.zip test_ probs_m5.npy || goto :error

echo.
echo Selesai. Upload submission_test.zip ke Codabench.
pause
exit /b 0

:error
echo.
echo GAGAL pada langkah di atas. Periksa pesan error-nya.
pause
exit /b 1