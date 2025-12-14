# Complete Experimental Results

## All 24 Strategies

| Rank | Strategy | Accuracy | Synth% | Description |
|------|----------|----------|--------|-------------|
| 1 | B1-all | **80.62%** | 0% | Full real diversity (128K) |
| 2 | B5-N2 | **80.18%** | 0% | Real (50K) + CLIP weak (78K) |
| 3 | C5 | **79.62%** | 15% | 5-stage gradual curriculum |
| 4 | C2-5stage | **79.54%** | 20% | 5-stage curriculum variant |
| 5 | B5 | **79.12%** | 0% | Real (50K) + Random weak (78K) |
| 6 | C6 | **78.80%** | 18% | Reverse curriculum |
| 7 | B3 | **77.86%** | 0% | Random weak only |
| 8 | B3-N2 | **77.56%** | 0% | CLIP weak only |
| 9 | C2-S2 | 76.04% | 25% | Filtered synthetic curriculum |
| 10 | C2 | 75.94% | 25% | 3-stage curriculum |
| 11 | C1-N2 | 74.46% | 33% | R→S→R |
| 12 | C1-S2 | 73.82% | 33% | R→S(filtered)→R |
| 13 | C3-Add | 70.94% | 41% | Additive W+S+R |
| 14 | B7 | 69.34% | 44% | All mixed |
| 15 | C1-Add | 68.36% | 47% | Additive R+S+W |
| 16 | C4-Sep | 65.36% | 45% | Sequential S→W→R |
| 17 | C3-Sep | 64.26% | 45% | Sequential W→S→R |
| 18 | C1-Sep | 59.46% | 45% | Sequential R→S→W |
| 19 | B6 | 56.92% | 56% | Synth + Weak |
| 20 | C2-Sep | 53.26% | 45% | Sequential R→W→S |
| 21 | C2-Add | 50.82% | 63% | Additive R+W+S |
| 22 | C4-Add | 45.74% | 45% | Additive S+W+R |
| **FAILED** | **B2** | **1.00%** | **100%** | **Synthetic-only** |
| **FAILED** | **B4** | **1.00%** | **66%** | **Real + Synthetic** |

## Key Findings

### 1. Diversity > Repetition (+1.50%)
- B1-all (128K unique): 80.62%
- B5 (50K repeated): 79.12%

### 2. CLIP ≈ Random Weak (-0.30%)
- B3 (Random): 77.86%
- B3-N2 (CLIP): 77.56%

### 3. Real Data Anchor (+2.62%)
- B3-N2 (Weak only): 77.56%
- B5-N2 (Real+Weak): 80.18%

### 4. Synthetic Toxicity (+78.12% gap!)
- B4 (Real+Synth): 1.00% ❌
- B5 (Real+Weak): 79.12% ✅

## Hardware & Time
- **Total GPU-hours**: ~800 hours
- **GPUs**: 8× NVIDIA A100 40GB
- **Wall-clock**: ~5 days (distributed)

See [Final Report PDF](../final_report/cvpr_report.pdf) for detailed analysis.
