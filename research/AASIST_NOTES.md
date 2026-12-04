# AASIST — Research Notes

## Full title
Audio Anti-Spoofing Using Integrated Spectro-Temporal
Graph Attention Networks.

## Role in VoiceGuard AI
AASIST is our established baseline anti-spoofing model.
We will reproduce and evaluate its original implementation
before attempting architectural modifications.

## Main problem
The model aims to distinguish bona-fide human speech
from spoofed or manipulated speech.

## Architecture concepts to understand
1. RawNet2-based encoder
2. Spectral graph representation
3. Temporal graph representation
4. Heterogeneous stacking graph attention
5. Max graph operation
6. Bona-fide / spoof classification

## Our use
- Establish a reproducible baseline.
- Evaluate on the official dataset partitions.
- Test short-duration and degraded audio separately.
- Compare later experiments against this baseline.

## Important implementation rule
Initially preserve the official implementation,
configuration and preprocessing.
Do not casually rewrite the architecture.

## Official resources
Paper: https://arxiv.org/abs/2110.01200
Repository: https://github.com/clovaai/aasist
