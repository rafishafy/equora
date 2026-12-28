# Equora Research: Forecast Saham, Keputusan Swing & Equity Research Suite

Platform web berbasis **Python + Streamlit (Cloud-Paper Light Mode)** yang ramah dibaca orang awam sekaligus lengkap untuk kebutuhan **lomba Equity Research**, mencakup saham **Indonesia (IDX)** dan **Global/US**. Seluruh data harga historis, profil fundamental, berita terkini, dan indikator makro ditarik **otomatis** tanpa perlu upload CSV manual.

---

## Fitur Utama (6 Modul Terintegrasi)

1. **Ringkasan & Prediksi (`overview`)**
   - Kesimpulan cepat dalam bahasa sehari-hari (*Layak Dibeli Bertahap*, *Cicil Saat Harga Turun*, *Pantau Dulu*, *Hindari*), kategori risiko (`Aman` / `Moderat` / `Tinggi`), **peluang harga naik vs turun (%)**, peluang koreksi ≥ 5%, **VaR 95%**, dan **5 alasan utama**.
   - **Chart 2-Panel ala TradingView** (Candlestick OHLC + EMA 20/50 + opsi Bollinger Bands + rentang **80% Conformal CI** + Lantai Support / Atap Resistance + Volume transaksi tersinkronisasi) beserta 4 kartu KPI bersparkline & bar chart.
   - Panduan titik harga beli/jual (*Entry, TP1, TP2, Stop Loss, R:R*), **Kalkulator Jumlah Lot Aman** (otomatis 1 Lot = 100 lembar untuk IDX), simulasi 3 skenario (**Bull / Base / Bear**), **Stress Test koreksi pasar**, & ekspor CSV harian.
2. **Akurasi & Pola Bulan (`backtest-seasonality`)**
   - **5 Model + Evidence-First Adaptive Ensemble:** `LightGBM Quantile` (*volatility-scaled target* + fitur eksogen makro), `Multi-Factor Ridge` (*mean-reversion*), `Statistik (Damped ETS)`, `Seasonal (Fourier Harmonic)`, dan `Baseline (Drift)` dengan **pemangkasan model lemah otomatis** (*weak-model pruning*).
   - **Detektor Rezim Hurst (`Trending` vs `Mean-Reverting`)** & **Kalibrasi *Conformal Prediction* 80% CI** pada 6–7 *walk-forward folds* lintas rezim (anti-leakage).
   - Grafik **Feature Importance ML (`LightGBM`)**, *auto-seasonality routing*, serta *bar chart* & *heatmap* return bulanan Jan–Des.
3. **Tren & Arus Uang (`technical-macro`)**
   - Suhu harga RSI-14, dorongan tren MACD, EMA 20/50/200, Bollinger Bands, ayunan harian ATR-14, dan level Lantai/Atap (Support/Resistance).
   - **Detektor Arus Uang & Anomali Volume** (CMF-20, tren OBV, rasio volume naik/turun, Volume Z-Score, peringatan *false breakout*).
   - **Rezim Pasar (`Risk-On / Risk-Off`)**, Beta saham, & korelasi 90 hari terhadap **IHSG, S&P 500, Kurs USD/IDR, Emas, dan Minyak WTI**.
4. **Profil & Berita (`profile-news`)**
   - Menjawab **"perusahaan ini milik siapa?"** lewat gabungan database referensi konglomerasi/pengendali utama IDX & US serta data *live* Yahoo Finance.
   - Diagram donut pembagian kepemilikan (**Pengendali vs Institusi vs Publik**) + daftar pemegang saham institusi terbesar.
   - **Live News & Sentiment Feed** gabungan **Yahoo Finance + Google News RSS (ID & EN)** dengan kamus sentimen finansial bilingual gratis (+ opsi `GEMINI_API_KEY` di sidebar untuk ringkasan Gemini 2.5 Flash).
5. **Valuasi & Lomba (`equity-research`)**
   - Kesimpulan langsung *"Apakah harganya wajar?"*, 8 rasio fundamental ber-tooltip awam, grafik tren keuangan terskala (**Rp Triliun / USD Miliar**) + **CAGR**, **3-Step DuPont ROE**, & **Peer Comparison (`MEDIAN PEERS`)**.
   - **Rincian `CAPM & WACC` otomatis**, konversi **dual-currency otomatis (`USD → IDR`)** untuk emiten komoditas IDX (`ADRO`, `MEDC`, `ITMG`, `INCO`), model **Two-Stage Residual Income** murni untuk perbankan (`BBCA`, `BBRI`, `BMRI`, `JPM`), **Two-Stage FCF DCF** untuk non-keuangan, **Blended 12M Target & Rating (`BUY` / `HOLD` / `SELL`)**, **Football Field Valuation Chart**, matriks sensitivitas 5×5, **Investment Thesis (Bull vs Bear)**, & ekspor laporan **HTML (siap `Ctrl+P → Save as PDF`)** + Markdown.
6. **Pencari Saham (`watchlist-scanner`)**
   - Memindai sekumpulan saham sekaligus, menampilkan 4 KPI ringkasan + grafik bar horizontal potensi return + tabel ranking, serta tombol cepat memuat emiten ke dashboard utama.

---

## Cara Menjalankan di Laptop (Lokal)

### Cara Paling Praktis (1-Klik di Windows)
Cukup **double-click** file `run_app.bat` di dalam folder proyek. Dashboard akan otomatis terbuka di browser pada `http://localhost:8501`.

### Lewat Terminal (PowerShell / Bash)
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

---

## Cara Deploy Gratis ke Web (Bisa Dibuka dari HP / Tablet / Ruang Lomba)

Repository GitHub: **https://github.com/rafishafy/equora**

1. Buka **[share.streamlit.io](https://share.streamlit.io)** dan login dengan akun GitHub (`rafishafy`).
2. Klik **Create app** → **Yup, I have an app** → pilih repository **`rafishafy/equora`**, branch **`main`**, dan main file path **`streamlit_app.py`**.
3. Klik **Deploy!** dalam ±2 menit aplikasi langsung online dengan URL publik gratis yang dapat dibuka dari perangkat mana saja tanpa perlu install Python.

---

## Disclaimer
Seluruh perhitungan, prediksi model, valuasi fundamental, dan skor sentimen berita dibuat untuk tujuan **riset edukasi, analisis pribadi, dan kompetisi equity research**. Pasar saham memiliki risiko kerugian; aplikasi ini bukan nasihat keuangan berlisensi.
