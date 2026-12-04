# Short-MGAA — Research Notes

## Paper
Audio Deepfake Detection at the First Greeting: "Hi!"

## Role in VoiceGuard AI
This paper provides our research direction for
short-duration and degraded-channel audio detection.

## Main focus
Detection from very short speech, including approximately
0.5 to 2 seconds, and robustness under degraded audio channels.

## Concepts to study
1. PCEM — Pixel-Channel Enhanced Module
2. MGAA — Multi-Granularity Adaptive Attention
3. FCEM — Frequency Compensation Enhanced Module
4. LFCC — Linear Frequency Cepstral Coefficients
5. CQCC — Constant-Q Cepstral Coefficients
6. MFCC — Mel-Frequency Cepstral Coefficients

## How it relates to our project
We will study these methods and investigate whether
selected feature or robustness ideas can improve our
baseline under short and degraded audio conditions.

## Important distinction
S-MGAA and AASIST are different architectures.
We will not assume their modules can simply be inserted
into AASIST without design and experiments.

## Paper
https://arxiv.org/abs/2601.19573
