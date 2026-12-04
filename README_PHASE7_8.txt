VOICEGUARD AI — PHASE 7 & PHASE 8 SCRIPTS

WHAT THIS BUNDLE ADDS
Phase 7:
- extract_advanced_features.py: MFCC, LFCC, CQT-based cepstral (CQCC-style approximation), pitch, spectral and energy features.
- analyze_features.py: feature distributions and correlation heatmap.
- train_ml_baselines.py: Random Forest and SVM using stratified out-of-fold predictions.
Phase 8:
- generate_robustness_conditions.py: 0.5/1/2-second clips, 20/10 dB SNR noise, MP3 64k/32k round-trip conditions.
- evaluate_robustness.py: calls the existing scripts/predict_aasist.py and writes prediction/summary CSVs.

IMPORTANT LIMITATIONS
- The CQCC-style descriptors here are based on CQT log magnitudes and DCT; they are an approximation, not a claim of a fully standards-compliant CQCC implementation.
- The dataset is currently a 40-sample pilot with one genuine speaker and one TTS source. Cross-validation metrics are exploratory and cannot establish generalization.
- Classical ML is a separate baseline; these features are NOT fused into AASIST.
- The robustness evaluator expects predict_aasist.py to print:
  Classification: BONAFIDE or SPOOF
  Bonafide score: <number>
  Spoof score: <number>
  This matches the output format previously observed in the project. If your script uses different labels, adjust parse_output() in evaluate_robustness.py.
- The short-audio tests use the current predictor's own padding/truncation behavior. Document this; do not claim native short-clip model support.
- Do not overwrite the original datasets or experiments/custom_features.csv.

INSTALL / RUN (PowerShell)
1. Open PowerShell:
   cd D:\VoiceGuard-AI
   .\.venv\Scripts\Activate.ps1

2. Install missing analysis packages:
   python -m pip install scikit-learn matplotlib joblib soundfile scipy

   Existing project should already have numpy and librosa. If import errors mention them:
   python -m pip install numpy librosa

3. Copy the scripts folder from this ZIP into D:\VoiceGuard-AI\scripts.
   Choose overwrite only if Windows asks about the NEW filenames. These are new filenames and should not overwrite your existing scripts.

PHASE 7
   python scripts\extract_advanced_features.py
   python scripts\analyze_features.py
   python scripts\train_ml_baselines.py

Expected outputs:
   experiments\features\advanced_features.csv
   experiments\plots\distribution_*.png
   experiments\plots\feature_correlation_heatmap.png
   experiments\plots\random_forest_confusion_matrix.png
   experiments\plots\svm_rbf_confusion_matrix.png
   experiments\plots\random_forest_feature_importance.png
   experiments\models\random_forest.joblib
   experiments\models\svm_rbf.joblib
   experiments\reports\ml_baseline_metrics.json
   experiments\reports\ml_baseline_predictions.csv
   experiments\reports\top_feature_importance.csv

PHASE 8
   python scripts\generate_robustness_conditions.py

This creates a separate experiments\conditions_v2 folder and does not overwrite your existing experiments\conditions folder.

Quick pilot (2 samples per class for each exact level: clean, each duration, each SNR and each bitrate):
   python scripts\evaluate_robustness.py

Full run (all generated files; 320 predictor runs for a 40-sample source dataset, and may take a long time because the existing predictor is launched once per audio file):
   python scripts\evaluate_robustness.py --max-per-class 0

Expected outputs:
   experiments\conditions_v2\conditions_manifest.csv
   experiments\reports\robustness_predictions.csv
   experiments\reports\robustness_summary.csv
   experiments\plots\robustness_accuracy.png

TROUBLESHOOTING
- If pandas import fails, this bundle does not require pandas. Activate .venv before installing/running.
- If FFmpeg is unavailable, the generator skips MP3 compression and still creates short/noisy conditions.
- If the predictor's output format differs, edit parse_output() in evaluate_robustness.py.
- If the CUDA run fails due to memory, run the existing predictor in CPU mode only if its script supports a device override; do not start training AASIST.
- Keep all original files. Back up before changing existing project code.
