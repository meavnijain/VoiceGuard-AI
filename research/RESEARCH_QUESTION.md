# VoiceGuard AI — Research Question

## Research question

Can we improve the robustness and practical detection
performance of an established audio anti-spoofing model
when processing short-duration, noisy and compressed
speech in real-time multisource environments?

## Baseline
AASIST.

## Research direction
Study short-audio and degraded-channel detection ideas
from Short-MGAA and evaluate selected acoustic features.

## Planned experiments
1. Baseline performance.
2. Short-duration audio: 0.5, 1 and 2 seconds.
3. Controlled background noise.
4. Audio compression.
5. MFCC, LFCC and CQCC feature analysis.
6. Feature fusion experiments, if justified.
7. Streaming inference latency.
8. Cross-dataset evaluation, where feasible.

## Evaluation metrics
- Equal Error Rate (EER)
- ROC-AUC
- Precision and recall
- False Positive Rate
- False Negative Rate
- Inference latency
- Real-Time Factor (RTF)

## Dataset
Primary dataset: ASVspoof 2019 Logical Access (LA).

Labels:
0 = bona-fide
1 = spoof

Official train, development and evaluation partitions
must be respected. The evaluation partition must never
be used for training.

## Limitations
ASVspoof 2019 LA does not represent every modern
voice-cloning system, every language or every real-world
recording environment. Results must be reported honestly.

## Research integrity
We will not claim improved accuracy or robustness
until experiments demonstrate it.
