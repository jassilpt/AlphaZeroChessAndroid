#pragma once
#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define SE_USE_NEON 1
#else
#define SE_USE_NEON 0
#endif

namespace se_pro {

constexpr int C_IN = 16;
constexpr int C = 28;
constexpr int H = 8;
constexpr int W = 8;
constexpr int HW = 64;
constexpr int PAD_W = 10;
constexpr int PAD_HW = 100;
constexpr int NUM_BLOCKS = 3;
constexpr int SE_HID = 8; // max(8, 28 / 4)
constexpr int DP = 48;
constexpr int V_CH = 2;
constexpr int V_FLAT = V_CH * HW; // 128
constexpr int V_HID = 48;
constexpr int NUM_W = 38;

constexpr int WEIGHT_SIZES[NUM_W] = {
    C * C_IN * 9, C,                 // 0-1: Stem
    C * C * 9, C, C * C * 9, C,      // 2-5: Block 1 convs
    SE_HID * C, SE_HID, C * SE_HID, C, // 6-9: Block 1 SE
    C * C * 9, C, C * C * 9, C,      // 10-13: Block 2 convs
    SE_HID * C, SE_HID, C * SE_HID, C, // 14-17: Block 2 SE
    C * C * 9, C, C * C * 9, C,      // 18-21: Block 3 convs
    SE_HID * C, SE_HID, C * SE_HID, C, // 22-25: Block 3 SE
    DP * C, DP,                      // 26-27: Policy From Q
    DP * C, DP,                      // 28-29: Policy To K
    HW, HW,                          // 30-31: bFrom, bTo
    V_CH * C, V_CH,                  // 32-33: Value conv1x1
    V_HID * V_FLAT, V_HID,           // 34-35: Value dense1
    3 * V_HID, 3                     // 36-37: Value WDL out
};

constexpr bool IS_WEIGHT[NUM_W] = {
    true, false,
    true, false, true, false, true, false, true, false,
    true, false, true, false, true, false, true, false,
    true, false, true, false, true, false, true, false,
    true, false, true, false, false, false,
    true, false, true, false, true, false
};

struct BlockCache {
    float xIn[C * HW];
    float padIn[C * PAD_HW];
    float xa[C * HW];
    float padXa[C * PAD_HW];
    float xb[C * HW];
    float pool[C];
    float seH[SE_HID];
    float seSig[C];
    float xOut[C * HW];
};

struct SeProEngine {
    std::mutex mtx;
    int stepCount = 0;
    int sessionSteps = 0;

    std::vector<float> weights[NUM_W];
    std::vector<float> mArrs[NUM_W];
    std::vector<float> vArrs[NUM_W];
    std::vector<float> gradArrs[NUM_W];

    // Pre-allocated scratch buffers (zero per-call heap allocations)
    float xBuf[C_IN * HW];
    float padX[C_IN * PAD_HW];
    float x0Buf[C * HW];
    BlockCache bCache[NUM_BLOCKS];
    float qMat[HW * DP];
    float kMat[HW * DP];
    float vFeatBuf[V_FLAT];
    float vhBuf[V_HID];
    float l3Buf[3];

    float dCurBuf[C * HW];
    float dNextBuf[C * HW];
    float dxaBuf[C * HW];
    float dxbBuf[C * HW];
    float dPoolBuf[C];
    float dSeHBuf[SE_HID];
    float dSeSigBuf[C];
    float dqBuf[HW * DP];
    float dkBuf[HW * DP];
    float dvfBuf[V_FLAT];
    float dvhBuf[V_HID];
    float dPadBuf[C * PAD_HW];
    float dPadInDummy[C_IN * PAD_HW];
    float dxDummyBuf[C_IN * HW];
    std::vector<float> pLogitsBuf;

    SeProEngine() : pLogitsBuf(256, 0.0f) {
        for (int i = 0; i < NUM_W; ++i) {
            weights[i].assign(WEIGHT_SIZES[i], 0.0f);
            mArrs[i].assign(WEIGHT_SIZES[i], 0.0f);
            vArrs[i].assign(WEIGHT_SIZES[i], 0.0f);
            gradArrs[i].assign(WEIGHT_SIZES[i], 0.0f);
        }
    }

    void resetMoments() {
        stepCount = 0;
        sessionSteps = 0;
        for (int i = 0; i < NUM_W; ++i) {
            std::fill(mArrs[i].begin(), mArrs[i].end(), 0.0f);
            std::fill(vArrs[i].begin(), vArrs[i].end(), 0.0f);
            std::fill(gradArrs[i].begin(), gradArrs[i].end(), 0.0f);
        }
    }
};

inline void decodePlanes(const int* active, int count, float* dst) {
    std::memset(dst, 0, sizeof(float) * C_IN * HW);
    constexpr int castlingBase = 12 * HW;
    for (int i = 0; i < count; ++i) {
        const int idx = active[i];
        if (idx >= 0 && idx < castlingBase) {
            dst[idx] = 1.0f;
        } else {
            const int cPlane = 12 + (idx - castlingBase);
            if (cPlane >= 12 && cPlane <= 15) {
                float* p = dst + cPlane * HW;
                for (int sq = 0; sq < HW; ++sq) p[sq] = 1.0f;
            }
        }
    }
}

inline void padPlanes(const float* src, int ch, float* padDst) {
    std::memset(padDst, 0, sizeof(float) * ch * PAD_HW);
    for (int c = 0; c < ch; ++c) {
        const float* s = src + c * HW;
        float* d = padDst + c * PAD_HW;
        for (int r = 0; r < H; ++r) {
            std::memcpy(d + (r + 1) * PAD_W + 1, s + r * W, sizeof(float) * W);
        }
    }
}

inline void conv3x3ForwardPadded(
    const float* __restrict__ padIn, int cIn,
    const float* __restrict__ w, const float* __restrict__ b, int cOut,
    float* __restrict__ out, bool applyRelu
) {
    for (int co = 0; co < cOut; ++co) {
        float* __restrict__ outC = out + co * HW;
        const float bias = b[co];
        for (int sq = 0; sq < HW; ++sq) outC[sq] = bias;

        const float* __restrict__ wCo = w + co * cIn * 9;
        for (int ci = 0; ci < cIn; ++ci) {
            const float* __restrict__ pBase = padIn + ci * PAD_HW;
            const float* __restrict__ wCi = wCo + ci * 9;

#if SE_USE_NEON
            const float32x4_t vw0 = vdupq_n_f32(wCi[0]);
            const float32x4_t vw1 = vdupq_n_f32(wCi[1]);
            const float32x4_t vw2 = vdupq_n_f32(wCi[2]);
            const float32x4_t vw3 = vdupq_n_f32(wCi[3]);
            const float32x4_t vw4 = vdupq_n_f32(wCi[4]);
            const float32x4_t vw5 = vdupq_n_f32(wCi[5]);
            const float32x4_t vw6 = vdupq_n_f32(wCi[6]);
            const float32x4_t vw7 = vdupq_n_f32(wCi[7]);
            const float32x4_t vw8 = vdupq_n_f32(wCi[8]);

            for (int r = 0; r < H; ++r) {
                const float* row0 = pBase + r * PAD_W;
                const float* row1 = row0 + PAD_W;
                const float* row2 = row1 + PAD_W;
                float* oRow = outC + r * W;

                float32x4_t acc0 = vld1q_f32(oRow);
                float32x4_t acc1 = vld1q_f32(oRow + 4);

                acc0 = vmlaq_f32(acc0, vld1q_f32(row0 + 0), vw0);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row0 + 1), vw1);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row0 + 2), vw2);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row1 + 0), vw3);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row1 + 1), vw4);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row1 + 2), vw5);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row2 + 0), vw6);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row2 + 1), vw7);
                acc0 = vmlaq_f32(acc0, vld1q_f32(row2 + 2), vw8);

                acc1 = vmlaq_f32(acc1, vld1q_f32(row0 + 4), vw0);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row0 + 5), vw1);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row0 + 6), vw2);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row1 + 4), vw3);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row1 + 5), vw4);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row1 + 6), vw5);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row2 + 4), vw6);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row2 + 5), vw7);
                acc1 = vmlaq_f32(acc1, vld1q_f32(row2 + 6), vw8);

                vst1q_f32(oRow, acc0);
                vst1q_f32(oRow + 4, acc1);
            }
#else
            const float w0 = wCi[0], w1 = wCi[1], w2 = wCi[2];
            const float w3 = wCi[3], w4 = wCi[4], w5 = wCi[5];
            const float w6 = wCi[6], w7 = wCi[7], w8 = wCi[8];
            for (int r = 0; r < H; ++r) {
                const float* p = pBase + (r + 1) * PAD_W + 1;
                float* oRow = outC + r * W;
                for (int c = 0; c < W; ++c) {
                    oRow[c] +=
                        p[c - 11] * w0 + p[c - 10] * w1 + p[c - 9] * w2 +
                        p[c - 1]  * w3 + p[c]      * w4 + p[c + 1] * w5 +
                        p[c + 9]  * w6 + p[c + 10] * w7 + p[c + 11] * w8;
                }
            }
#endif
        }

        if (applyRelu) {
            for (int sq = 0; sq < HW; ++sq) {
                if (outC[sq] < 0.0f) outC[sq] = 0.0f;
            }
        }
    }
}

inline void conv3x3BackwardPadded(
    const float* __restrict__ padIn, int cIn,
    const float* __restrict__ w, int cOut,
    const float* __restrict__ dOut, float* __restrict__ dIn,
    float* __restrict__ dPadTmp,
    float* __restrict__ gw, float* __restrict__ gb
) {
    std::memset(dPadTmp, 0, sizeof(float) * cIn * PAD_HW);
    for (int co = 0; co < cOut; ++co) {
        const float* __restrict__ dOutC = dOut + co * HW;
        float bSum = 0.0f;
        for (int sq = 0; sq < HW; ++sq) bSum += dOutC[sq];
        gb[co] += bSum;

        const float* __restrict__ wCo = w + co * cIn * 9;
        float* __restrict__ gwCo = gw + co * cIn * 9;

        for (int ci = 0; ci < cIn; ++ci) {
            const float* __restrict__ pBase = padIn + ci * PAD_HW;
            float* __restrict__ dPBase = dPadTmp + ci * PAD_HW;
            const float* __restrict__ wCi = wCo + ci * 9;
            float* __restrict__ gwCi = gwCo + ci * 9;

            const float w0 = wCi[0], w1 = wCi[1], w2 = wCi[2];
            const float w3 = wCi[3], w4 = wCi[4], w5 = wCi[5];
            const float w6 = wCi[6], w7 = wCi[7], w8 = wCi[8];

            float gw0 = 0.0f, gw1 = 0.0f, gw2 = 0.0f;
            float gw3 = 0.0f, gw4 = 0.0f, gw5 = 0.0f;
            float gw6 = 0.0f, gw7 = 0.0f, gw8 = 0.0f;

#if SE_USE_NEON
            float32x4_t vgw0 = vdupq_n_f32(0.0f), vgw1 = vdupq_n_f32(0.0f), vgw2 = vdupq_n_f32(0.0f);
            float32x4_t vgw3 = vdupq_n_f32(0.0f), vgw4 = vdupq_n_f32(0.0f), vgw5 = vdupq_n_f32(0.0f);
            float32x4_t vgw6 = vdupq_n_f32(0.0f), vgw7 = vdupq_n_f32(0.0f), vgw8 = vdupq_n_f32(0.0f);
            const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1), vw2 = vdupq_n_f32(w2);
            const float32x4_t vw3 = vdupq_n_f32(w3), vw4 = vdupq_n_f32(w4), vw5 = vdupq_n_f32(w5);
            const float32x4_t vw6 = vdupq_n_f32(w6), vw7 = vdupq_n_f32(w7), vw8 = vdupq_n_f32(w8);

            for (int r = 0; r < H; ++r) {
                const float* dRow = dOutC + r * W;
                const float32x4_t g0 = vld1q_f32(dRow);
                const float32x4_t g1 = vld1q_f32(dRow + 4);
                const float* pr0 = pBase + r * PAD_W;
                const float* pr1 = pr0 + PAD_W;
                const float* pr2 = pr1 + PAD_W;

                vgw0 = vmlaq_f32(vgw0, g0, vld1q_f32(pr0 + 0));
                vgw1 = vmlaq_f32(vgw1, g0, vld1q_f32(pr0 + 1));
                vgw2 = vmlaq_f32(vgw2, g0, vld1q_f32(pr0 + 2));
                vgw3 = vmlaq_f32(vgw3, g0, vld1q_f32(pr1 + 0));
                vgw4 = vmlaq_f32(vgw4, g0, vld1q_f32(pr1 + 1));
                vgw5 = vmlaq_f32(vgw5, g0, vld1q_f32(pr1 + 2));
                vgw6 = vmlaq_f32(vgw6, g0, vld1q_f32(pr2 + 0));
                vgw7 = vmlaq_f32(vgw7, g0, vld1q_f32(pr2 + 1));
                vgw8 = vmlaq_f32(vgw8, g0, vld1q_f32(pr2 + 2));

                vgw0 = vmlaq_f32(vgw0, g1, vld1q_f32(pr0 + 4));
                vgw1 = vmlaq_f32(vgw1, g1, vld1q_f32(pr0 + 5));
                vgw2 = vmlaq_f32(vgw2, g1, vld1q_f32(pr0 + 6));
                vgw3 = vmlaq_f32(vgw3, g1, vld1q_f32(pr1 + 4));
                vgw4 = vmlaq_f32(vgw4, g1, vld1q_f32(pr1 + 5));
                vgw5 = vmlaq_f32(vgw5, g1, vld1q_f32(pr1 + 6));
                vgw6 = vmlaq_f32(vgw6, g1, vld1q_f32(pr2 + 4));
                vgw7 = vmlaq_f32(vgw7, g1, vld1q_f32(pr2 + 5));
                vgw8 = vmlaq_f32(vgw8, g1, vld1q_f32(pr2 + 6));

                float* dpr0 = dPBase + r * PAD_W;
                float* dpr1 = dpr0 + PAD_W;
                float* dpr2 = dpr1 + PAD_W;

                vst1q_f32(dpr0 + 0, vmlaq_f32(vld1q_f32(dpr0 + 0), g0, vw0));
                vst1q_f32(dpr0 + 4, vmlaq_f32(vld1q_f32(dpr0 + 4), g1, vw0));
                vst1q_f32(dpr0 + 1, vmlaq_f32(vld1q_f32(dpr0 + 1), g0, vw1));
                vst1q_f32(dpr0 + 5, vmlaq_f32(vld1q_f32(dpr0 + 5), g1, vw1));
                vst1q_f32(dpr0 + 2, vmlaq_f32(vld1q_f32(dpr0 + 2), g0, vw2));
                vst1q_f32(dpr0 + 6, vmlaq_f32(vld1q_f32(dpr0 + 6), g1, vw2));

                vst1q_f32(dpr1 + 0, vmlaq_f32(vld1q_f32(dpr1 + 0), g0, vw3));
                vst1q_f32(dpr1 + 4, vmlaq_f32(vld1q_f32(dpr1 + 4), g1, vw3));
                vst1q_f32(dpr1 + 1, vmlaq_f32(vld1q_f32(dpr1 + 1), g0, vw4));
                vst1q_f32(dpr1 + 5, vmlaq_f32(vld1q_f32(dpr1 + 5), g1, vw4));
                vst1q_f32(dpr1 + 2, vmlaq_f32(vld1q_f32(dpr1 + 2), g0, vw5));
                vst1q_f32(dpr1 + 6, vmlaq_f32(vld1q_f32(dpr1 + 6), g1, vw5));

                vst1q_f32(dpr2 + 0, vmlaq_f32(vld1q_f32(dpr2 + 0), g0, vw6));
                vst1q_f32(dpr2 + 4, vmlaq_f32(vld1q_f32(dpr2 + 4), g1, vw6));
                vst1q_f32(dpr2 + 1, vmlaq_f32(vld1q_f32(dpr2 + 1), g0, vw7));
                vst1q_f32(dpr2 + 5, vmlaq_f32(vld1q_f32(dpr2 + 5), g1, vw7));
                vst1q_f32(dpr2 + 2, vmlaq_f32(vld1q_f32(dpr2 + 2), g0, vw8));
                vst1q_f32(dpr2 + 6, vmlaq_f32(vld1q_f32(dpr2 + 6), g1, vw8));
            }
            auto hsum = [](float32x4_t v) -> float {
                float tmp[4]; vst1q_f32(tmp, v); return tmp[0] + tmp[1] + tmp[2] + tmp[3];
            };
            gw0 = hsum(vgw0); gw1 = hsum(vgw1); gw2 = hsum(vgw2);
            gw3 = hsum(vgw3); gw4 = hsum(vgw4); gw5 = hsum(vgw5);
            gw6 = hsum(vgw6); gw7 = hsum(vgw7); gw8 = hsum(vgw8);
#else
            for (int r = 0; r < H; ++r) {
                const int rowOff = (r + 1) * PAD_W + 1;
                const float* p = pBase + rowOff;
                float* dp = dPBase + rowOff;
                const float* dRow = dOutC + r * W;
                for (int c = 0; c < W; ++c) {
                    const float g = dRow[c];
                    if (g == 0.0f) continue;
                    gw0 += g * p[c - 11]; gw1 += g * p[c - 10]; gw2 += g * p[c - 9];
                    gw3 += g * p[c - 1];  gw4 += g * p[c];      gw5 += g * p[c + 1];
                    gw6 += g * p[c + 9];  gw7 += g * p[c + 10]; gw8 += g * p[c + 11];

                    dp[c - 11] += g * w0; dp[c - 10] += g * w1; dp[c - 9] += g * w2;
                    dp[c - 1]  += g * w3; dp[c]      += g * w4; dp[c + 1] += g * w5;
                    dp[c + 9]  += g * w6; dp[c + 10] += g * w7; dp[c + 11] += g * w8;
                }
            }
#endif
            gwCi[0] += gw0; gwCi[1] += gw1; gwCi[2] += gw2;
            gwCi[3] += gw3; gwCi[4] += gw4; gwCi[5] += gw5;
            gwCi[6] += gw6; gwCi[7] += gw7; gwCi[8] += gw8;
        }
    }

    for (int ci = 0; ci < cIn; ++ci) {
        float* dOff = dIn + ci * HW;
        const float* pBase = dPadTmp + ci * PAD_HW;
        for (int r = 0; r < H; ++r) {
            const float* pRow = pBase + (r + 1) * PAD_W + 1;
            float* dRow = dOff + r * W;
            for (int c = 0; c < W; ++c) dRow[c] += pRow[c];
        }
    }
}

inline float dot48(const float* __restrict__ a, const float* __restrict__ b) {
    float s = 0.0f;
    for (int d = 0; d < DP; ++d) s += a[d] * b[d];
    return s;
}

inline void forwardAll(SeProEngine* eng, const int* activeIndices, int activeCount) {
    decodePlanes(activeIndices, activeCount, eng->xBuf);
    padPlanes(eng->xBuf, C_IN, eng->padX);
    conv3x3ForwardPadded(eng->padX, C_IN, eng->weights[0].data(), eng->weights[1].data(), C, eng->x0Buf, true);

    const float* cur = eng->x0Buf;
    for (int b = 0; b < NUM_BLOCKS; ++b) {
        BlockCache& bc = eng->bCache[b];
        const int o = 2 + b * 8;
        std::memcpy(bc.xIn, cur, sizeof(bc.xIn));
        padPlanes(bc.xIn, C, bc.padIn);
        conv3x3ForwardPadded(bc.padIn, C, eng->weights[o + 0].data(), eng->weights[o + 1].data(), C, bc.xa, true);
        padPlanes(bc.xa, C, bc.padXa);
        conv3x3ForwardPadded(bc.padXa, C, eng->weights[o + 2].data(), eng->weights[o + 3].data(), C, bc.xb, false);

        for (int c = 0; c < C; ++c) {
            float s = 0.0f;
            const float* xbC = bc.xb + c * HW;
            for (int sq = 0; sq < HW; ++sq) s += xbC[sq];
            bc.pool[c] = s / HW;
        }
        const float* seW1 = eng->weights[o + 4].data();
        const float* seB1 = eng->weights[o + 5].data();
        for (int i = 0; i < SE_HID; ++i) {
            float s = seB1[i];
            const float* wRow = seW1 + i * C;
            for (int c = 0; c < C; ++c) s += wRow[c] * bc.pool[c];
            bc.seH[i] = s > 0.0f ? s : 0.0f;
        }
        const float* seW2 = eng->weights[o + 6].data();
        const float* seB2 = eng->weights[o + 7].data();
        for (int c = 0; c < C; ++c) {
            float s = seB2[c];
            const float* wRow = seW2 + c * SE_HID;
            for (int i = 0; i < SE_HID; ++i) s += wRow[i] * bc.seH[i];
            s = std::clamp(s, -15.0f, 15.0f);
            const float sc = 1.0f / (1.0f + std::exp(-s));
            bc.seSig[c] = sc;
            const float* xbC = bc.xb + c * HW;
            const float* xInC = bc.xIn + c * HW;
            float* xoC = bc.xOut + c * HW;
            for (int sq = 0; sq < HW; ++sq) {
                const float v = xbC[sq] * sc + xInC[sq];
                xoC[sq] = v > 0.0f ? v : 0.0f;
            }
        }
        cur = bc.xOut;
    }

    const float* towerOut = eng->bCache[NUM_BLOCKS - 1].xOut;

    // From-To Policy Q[64, DP], K[64, DP]
    const float* wQ = eng->weights[26].data();
    const float* bQ = eng->weights[27].data();
    const float* wK = eng->weights[28].data();
    const float* bK = eng->weights[29].data();
    for (int sq = 0; sq < HW; ++sq) {
        float* qRow = eng->qMat + sq * DP;
        float* kRow = eng->kMat + sq * DP;
        for (int d = 0; d < DP; ++d) {
            float sqv = bQ[d], skv = bK[d];
            const float* wQr = wQ + d * C;
            const float* wKr = wK + d * C;
            for (int c = 0; c < C; ++c) {
                const float feat = towerOut[c * HW + sq];
                sqv += wQr[c] * feat;
                skv += wKr[c] * feat;
            }
            qRow[d] = sqv;
            kRow[d] = skv;
        }
    }

    // WDL Value Head
    const float* wVC = eng->weights[32].data();
    const float* bVC = eng->weights[33].data();
    for (int vc = 0; vc < V_CH; ++vc) {
        float* vfC = eng->vFeatBuf + vc * HW;
        const float bias = bVC[vc];
        for (int sq = 0; sq < HW; ++sq) vfC[sq] = bias;
        const float* wRow = wVC + vc * C;
        for (int c = 0; c < C; ++c) {
            const float wt = wRow[c];
            const float* inC = towerOut + c * HW;
            for (int sq = 0; sq < HW; ++sq) vfC[sq] += inC[sq] * wt;
        }
        for (int sq = 0; sq < HW; ++sq) if (vfC[sq] < 0.0f) vfC[sq] = 0.0f;
    }

    const float* wv1 = eng->weights[34].data();
    const float* bv1 = eng->weights[35].data();
    for (int i = 0; i < V_HID; ++i) {
        float s = bv1[i];
        const float* wRow = wv1 + i * V_FLAT;
        for (int j = 0; j < V_FLAT; ++j) s += wRow[j] * eng->vFeatBuf[j];
        eng->vhBuf[i] = s > 0.0f ? s : 0.0f;
    }

    const float* wv2 = eng->weights[36].data();
    const float* bv2 = eng->weights[37].data();
    for (int k = 0; k < 3; ++k) {
        float s = bv2[k];
        const float* wRow = wv2 + k * V_HID;
        for (int i = 0; i < V_HID; ++i) s += wRow[i] * eng->vhBuf[i];
        eng->l3Buf[k] = s;
    }
}

inline void adamUpdate(
    float* __restrict__ w, const float* __restrict__ gArr,
    float* __restrict__ m, float* __restrict__ v, int size,
    float lr, float wd, float b1Corr, float b2Corr
) {
    for (int i = 0; i < size; ++i) {
        float g = gArr[i];
        if (wd > 0.0f) g += wd * w[i];
        if (g > 1.0f) g = 1.0f;
        else if (g < -1.0f) g = -1.0f;
        m[i] = 0.9f * m[i] + 0.1f * g;
        v[i] = 0.999f * v[i] + 0.001f * g * g;
        w[i] -= lr * (m[i] / b1Corr) / (std::sqrt(v[i] / b2Corr) + 1e-8f);
    }
}

} // namespace se_pro

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_createHandle(JNIEnv*, jclass) {
    auto* eng = new se_pro::SeProEngine();
    return reinterpret_cast<jlong>(eng);
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_destroyHandle(JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<se_pro::SeProEngine*>(handle);
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_setStepCount(JNIEnv*, jclass, jlong handle, jint steps) {
    auto* eng = reinterpret_cast<se_pro::SeProEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    eng->stepCount = steps;
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_resetMoments(JNIEnv*, jclass, jlong handle) {
    auto* eng = reinterpret_cast<se_pro::SeProEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    eng->resetMoments();
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_syncWeightsToNative(
    JNIEnv* env, jclass, jlong handle, jobjectArray weightArrays, jint steps, jboolean resetMomentsFlag
) {
    auto* eng = reinterpret_cast<se_pro::SeProEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    if (resetMomentsFlag) eng->resetMoments();
    eng->stepCount = steps;

    for (int i = 0; i < se_pro::NUM_W; ++i) {
        auto arr = reinterpret_cast<jfloatArray>(env->GetObjectArrayElement(weightArrays, i));
        const jsize len = env->GetArrayLength(arr);
        const int copyLen = std::min<int>(len, se_pro::WEIGHT_SIZES[i]);
        env->GetFloatArrayRegion(arr, 0, copyLen, eng->weights[i].data());
        env->DeleteLocalRef(arr);
    }
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_syncWeightsFromNative(
    JNIEnv* env, jclass, jlong handle, jobjectArray weightArrays
) {
    auto* eng = reinterpret_cast<se_pro::SeProEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    for (int i = 0; i < se_pro::NUM_W; ++i) {
        auto arr = reinterpret_cast<jfloatArray>(env->GetObjectArrayElement(weightArrays, i));
        const jsize len = env->GetArrayLength(arr);
        const int copyLen = std::min<int>(len, se_pro::WEIGHT_SIZES[i]);
        env->SetFloatArrayRegion(arr, 0, copyLen, eng->weights[i].data());
        env->DeleteLocalRef(arr);
    }
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_cloneState(
    JNIEnv*, jclass, jlong srcHandle, jlong dstHandle
) {
    auto* src = reinterpret_cast<se_pro::SeProEngine*>(srcHandle);
    auto* dst = reinterpret_cast<se_pro::SeProEngine*>(dstHandle);
    if (src == dst) return;
    std::scoped_lock lock(src->mtx, dst->mtx);
    dst->stepCount = src->stepCount;
    for (int i = 0; i < se_pro::NUM_W; ++i) {
        std::memcpy(dst->weights[i].data(), src->weights[i].data(), sizeof(float) * se_pro::WEIGHT_SIZES[i]);
    }
}

JNIEXPORT jfloatArray JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_evaluate(
    JNIEnv* env, jclass, jlong handle, jintArray jActive, jintArray jLegal
) {
    auto* eng = reinterpret_cast<se_pro::SeProEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);

    const jsize activeLen = env->GetArrayLength(jActive);
    const jsize legalLen = env->GetArrayLength(jLegal);

    std::vector<int> active(activeLen);
    if (activeLen > 0) env->GetIntArrayRegion(jActive, 0, activeLen, active.data());
    std::vector<int> legal(legalLen);
    if (legalLen > 0) env->GetIntArrayRegion(jLegal, 0, legalLen, legal.data());

    se_pro::forwardAll(eng, active.data(), activeLen);

    const float mx3 = std::max({eng->l3Buf[0], eng->l3Buf[1], eng->l3Buf[2]});
    const float ew = std::exp(eng->l3Buf[0] - mx3);
    const float ed = std::exp(eng->l3Buf[1] - mx3);
    const float el = std::exp(eng->l3Buf[2] - mx3);
    const float value = (ew - el) / (ew + ed + el);

    std::vector<float> out(1 + legalLen, 0.0f);
    out[0] = value;

    if (legalLen > 0) {
        const float invSqrtD = 1.0f / std::sqrt(static_cast<float>(se_pro::DP));
        const float* bFrom = eng->weights[30].data();
        const float* bTo = eng->weights[31].data();
        float maxL = -1e30f;
        for (int k = 0; k < legalLen; ++k) {
            const int a = legal[k];
            float s = 0.0f;
            if (a >= 0 && a < se_pro::HW * se_pro::HW) {
                const int f = a / 64, t = a % 64;
                const float dot = se_pro::dot48(eng->qMat + f * se_pro::DP, eng->kMat + t * se_pro::DP);
                s = bFrom[f] + bTo[t] + dot * invSqrtD;
            }
            out[1 + k] = s;
            if (s > maxL) maxL = s;
        }
        float sumExp = 0.0f;
        for (int k = 0; k < legalLen; ++k) {
            const float e = std::exp(out[1 + k] - maxL);
            out[1 + k] = e;
            sumExp += e;
        }
        if (sumExp > 0.0f) {
            const float inv = 1.0f / sumExp;
            for (int k = 0; k < legalLen; ++k) out[1 + k] *= inv;
        }
    }

    jfloatArray jOut = env->NewFloatArray(1 + legalLen);
    env->SetFloatArrayRegion(jOut, 0, 1 + legalLen, out.data());
    return jOut;
}

JNIEXPORT jfloatArray JNICALL
Java_com_jassilpt_alphazerochess_ai_SeResNetProNative_trainBatch(
    JNIEnv* env, jclass, jlong handle, jint bs,
    jintArray jFlatActive, jintArray jActiveOffsets,
    jintArray jFlatLegal, jintArray jLegalOffsets,
    jfloatArray jFlatTargetPi, jfloatArray jTargetZ,
    jfloat lr
) {
    auto* eng = reinterpret_cast<se_pro::SeProEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);

    if (bs <= 0) {
        jfloatArray emptyOut = env->NewFloatArray(3);
        float z[3] = {0.0f, 0.0f, static_cast<float>(eng->stepCount)};
        env->SetFloatArrayRegion(emptyOut, 0, 3, z);
        return emptyOut;
    }

    const jsize faLen = env->GetArrayLength(jFlatActive);
    const jsize flLen = env->GetArrayLength(jFlatLegal);
    std::vector<int> flatActive(faLen);
    if (faLen > 0) env->GetIntArrayRegion(jFlatActive, 0, faLen, flatActive.data());
    std::vector<int> activeOffsets(bs + 1);
    env->GetIntArrayRegion(jActiveOffsets, 0, bs + 1, activeOffsets.data());
    std::vector<int> flatLegal(flLen);
    if (flLen > 0) env->GetIntArrayRegion(jFlatLegal, 0, flLen, flatLegal.data());
    std::vector<int> legalOffsets(bs + 1);
    env->GetIntArrayRegion(jLegalOffsets, 0, bs + 1, legalOffsets.data());
    std::vector<float> flatTargetPi(flLen);
    if (flLen > 0) env->GetFloatArrayRegion(jFlatTargetPi, 0, flLen, flatTargetPi.data());
    std::vector<float> targetZ(bs);
    env->GetFloatArrayRegion(jTargetZ, 0, bs, targetZ.data());

    for (int k = 0; k < se_pro::NUM_W; ++k) {
        std::fill(eng->gradArrs[k].begin(), eng->gradArrs[k].end(), 0.0f);
    }

    const float invB = 1.0f / static_cast<float>(bs);
    const float invSqrtD = 1.0f / std::sqrt(static_cast<float>(se_pro::DP));
    float totalVLoss = 0.0f;
    float totalPLoss = 0.0f;

    for (int sIdx = 0; sIdx < bs; ++sIdx) {
        const int aStart = activeOffsets[sIdx];
        const int aCount = activeOffsets[sIdx + 1] - aStart;
        se_pro::forwardAll(eng, flatActive.data() + aStart, aCount);

        const float* towerOut = eng->bCache[se_pro::NUM_BLOCKS - 1].xOut;

        // 1. WDL Value Loss & Backward
        const float z = std::clamp(targetZ[sIdx], -1.0f, 1.0f);
        const float tw = (z >= 0.0f) ? z : 0.0f;
        const float td = (z >= 0.0f) ? (1.0f - z) : (1.0f + z);
        const float tl = (z >= 0.0f) ? 0.0f : -z;
        const float mx3 = std::max({eng->l3Buf[0], eng->l3Buf[1], eng->l3Buf[2]});
        const float ew = std::exp(eng->l3Buf[0] - mx3);
        const float ed = std::exp(eng->l3Buf[1] - mx3);
        const float el = std::exp(eng->l3Buf[2] - mx3);
        const float s3 = ew + ed + el;
        const float pw = ew / s3, pd = ed / s3, pl = el / s3;
        totalVLoss += -(
            tw * std::log(std::max(1e-7f, pw)) +
            td * std::log(std::max(1e-7f, pd)) +
            tl * std::log(std::max(1e-7f, pl))
        );
        const float dl3[3] = {(pw - tw) * invB, (pd - td) * invB, (pl - tl) * invB};

        std::memset(eng->dvhBuf, 0, sizeof(eng->dvhBuf));
        const float* wv2 = eng->weights[36].data();
        float* gwv2 = eng->gradArrs[36].data();
        float* gbv2 = eng->gradArrs[37].data();
        for (int k = 0; k < 3; ++k) {
            const float d = dl3[k];
            gbv2[k] += d;
            for (int i = 0; i < se_pro::V_HID; ++i) {
                gwv2[k * se_pro::V_HID + i] += d * eng->vhBuf[i];
                eng->dvhBuf[i] += d * wv2[k * se_pro::V_HID + i];
            }
        }
        for (int i = 0; i < se_pro::V_HID; ++i) {
            if (eng->vhBuf[i] <= 0.0f) eng->dvhBuf[i] = 0.0f;
        }
        std::memset(eng->dvfBuf, 0, sizeof(eng->dvfBuf));
        const float* wv1 = eng->weights[34].data();
        float* gwv1 = eng->gradArrs[34].data();
        float* gbv1 = eng->gradArrs[35].data();
        for (int i = 0; i < se_pro::V_HID; ++i) {
            const float d = eng->dvhBuf[i];
            if (d == 0.0f) continue;
            gbv1[i] += d;
            const float* wRow = wv1 + i * se_pro::V_FLAT;
            float* gwRow = gwv1 + i * se_pro::V_FLAT;
            for (int j = 0; j < se_pro::V_FLAT; ++j) {
                gwRow[j] += d * eng->vFeatBuf[j];
                eng->dvfBuf[j] += d * wRow[j];
            }
        }
        std::memset(eng->dCurBuf, 0, sizeof(eng->dCurBuf));
        const float* wVC = eng->weights[32].data();
        float* gwVC = eng->gradArrs[32].data();
        float* gbVC = eng->gradArrs[33].data();
        for (int vc = 0; vc < se_pro::V_CH; ++vc) {
            for (int sq = 0; sq < se_pro::HW; ++sq) {
                if (eng->vFeatBuf[vc * se_pro::HW + sq] <= 0.0f) continue;
                const float d = eng->dvfBuf[vc * se_pro::HW + sq];
                gbVC[vc] += d;
                for (int c = 0; c < se_pro::C; ++c) {
                    gwVC[vc * se_pro::C + c] += d * towerOut[c * se_pro::HW + sq];
                    eng->dCurBuf[c * se_pro::HW + sq] += d * wVC[vc * se_pro::C + c];
                }
            }
        }

        // 2. From-To Policy Loss & Backward
        std::memset(eng->dqBuf, 0, sizeof(eng->dqBuf));
        std::memset(eng->dkBuf, 0, sizeof(eng->dkBuf));
        const int lStart = legalOffsets[sIdx];
        const int numL = legalOffsets[sIdx + 1] - lStart;
        if (numL > 0) {
            if (static_cast<int>(eng->pLogitsBuf.size()) < numL) eng->pLogitsBuf.resize(numL);
            const float* bFrom = eng->weights[30].data();
            const float* bTo = eng->weights[31].data();
            float maxL = -1e30f;
            for (int k = 0; k < numL; ++k) {
                const int a = flatLegal[lStart + k];
                const int f = a / 64, t = a % 64;
                const float dot = se_pro::dot48(eng->qMat + f * se_pro::DP, eng->kMat + t * se_pro::DP);
                const float l = bFrom[f] + bTo[t] + dot * invSqrtD;
                eng->pLogitsBuf[k] = l;
                if (l > maxL) maxL = l;
            }
            float sumExp = 0.0f;
            for (int k = 0; k < numL; ++k) {
                const float e = std::exp(eng->pLogitsBuf[k] - maxL);
                eng->pLogitsBuf[k] = e;
                sumExp += e;
            }
            const float invSum = sumExp > 0.0f ? (1.0f / sumExp) : 1.0f;
            float* gbFrom = eng->gradArrs[30].data();
            float* gbTo = eng->gradArrs[31].data();
            for (int k = 0; k < numL; ++k) {
                const float prob = eng->pLogitsBuf[k] * invSum;
                const float targetP = flatTargetPi[lStart + k];
                if (targetP > 0.0f) totalPLoss += -targetP * std::log(std::max(1e-7f, prob));
                const float gL = (prob - targetP) * invB;
                const int a = flatLegal[lStart + k];
                const int f = a / 64, t = a % 64;
                gbFrom[f] += gL;
                gbTo[t] += gL;
                const float gDot = gL * invSqrtD;
                float* dqf = eng->dqBuf + f * se_pro::DP;
                float* dkt = eng->dkBuf + t * se_pro::DP;
                const float* qf = eng->qMat + f * se_pro::DP;
                const float* kt = eng->kMat + t * se_pro::DP;
                for (int d = 0; d < se_pro::DP; ++d) {
                    dqf[d] += gDot * kt[d];
                    dkt[d] += gDot * qf[d];
                }
            }
        }
        const float* wQ = eng->weights[26].data();
        const float* wK = eng->weights[28].data();
        float* gwQ = eng->gradArrs[26].data();
        float* gbQ = eng->gradArrs[27].data();
        float* gwK = eng->gradArrs[28].data();
        float* gbK = eng->gradArrs[29].data();
        for (int sq = 0; sq < se_pro::HW; ++sq) {
            for (int d = 0; d < se_pro::DP; ++d) {
                const float gdq = eng->dqBuf[sq * se_pro::DP + d];
                const float gdk = eng->dkBuf[sq * se_pro::DP + d];
                gbQ[d] += gdq;
                gbK[d] += gdk;
                for (int c = 0; c < se_pro::C; ++c) {
                    const float feat = towerOut[c * se_pro::HW + sq];
                    gwQ[d * se_pro::C + c] += gdq * feat;
                    gwK[d * se_pro::C + c] += gdk * feat;
                    eng->dCurBuf[c * se_pro::HW + sq] += gdq * wQ[d * se_pro::C + c] + gdk * wK[d * se_pro::C + c];
                }
            }
        }

        // 3. SE-ResBlocks Backward
        for (int b = se_pro::NUM_BLOCKS - 1; b >= 0; --b) {
            const se_pro::BlockCache& bc = eng->bCache[b];
            const int o = 2 + b * 8;
            std::memset(eng->dNextBuf, 0, sizeof(eng->dNextBuf));
            std::memset(eng->dxbBuf, 0, sizeof(eng->dxbBuf));

            for (int c = 0; c < se_pro::C; ++c) {
                const float sc = bc.seSig[c];
                float dSc = 0.0f;
                const float* xoC = bc.xOut + c * se_pro::HW;
                const float* xbC = bc.xb + c * se_pro::HW;
                const float* dCurC = eng->dCurBuf + c * se_pro::HW;
                float* dNextC = eng->dNextBuf + c * se_pro::HW;
                float* dxbC = eng->dxbBuf + c * se_pro::HW;
                for (int sq = 0; sq < se_pro::HW; ++sq) {
                    if (xoC[sq] <= 0.0f) continue;
                    const float dxo = dCurC[sq];
                    dNextC[sq] += dxo;
                    dxbC[sq] += dxo * sc;
                    dSc += dxo * xbC[sq];
                }
                eng->dSeSigBuf[c] = dSc * sc * (1.0f - sc);
            }

            std::memset(eng->dSeHBuf, 0, sizeof(eng->dSeHBuf));
            const float* seW2 = eng->weights[o + 6].data();
            float* gSeW2 = eng->gradArrs[o + 6].data();
            float* gSeB2 = eng->gradArrs[o + 7].data();
            for (int c = 0; c < se_pro::C; ++c) {
                const float ds = eng->dSeSigBuf[c];
                gSeB2[c] += ds;
                for (int i = 0; i < se_pro::SE_HID; ++i) {
                    gSeW2[c * se_pro::SE_HID + i] += ds * bc.seH[i];
                    eng->dSeHBuf[i] += ds * seW2[c * se_pro::SE_HID + i];
                }
            }

            std::memset(eng->dPoolBuf, 0, sizeof(eng->dPoolBuf));
            const float* seW1 = eng->weights[o + 4].data();
            float* gSeW1 = eng->gradArrs[o + 4].data();
            float* gSeB1 = eng->gradArrs[o + 5].data();
            for (int i = 0; i < se_pro::SE_HID; ++i) {
                if (bc.seH[i] <= 0.0f) continue;
                const float dh = eng->dSeHBuf[i];
                gSeB1[i] += dh;
                for (int c = 0; c < se_pro::C; ++c) {
                    gSeW1[i * se_pro::C + c] += dh * bc.pool[c];
                    eng->dPoolBuf[c] += dh * seW1[i * se_pro::C + c];
                }
            }
            for (int c = 0; c < se_pro::C; ++c) {
                const float dp = eng->dPoolBuf[c] / se_pro::HW;
                float* dxbC = eng->dxbBuf + c * se_pro::HW;
                for (int sq = 0; sq < se_pro::HW; ++sq) dxbC[sq] += dp;
            }

            std::memset(eng->dxaBuf, 0, sizeof(eng->dxaBuf));
            se_pro::conv3x3BackwardPadded(
                bc.padXa, se_pro::C, eng->weights[o + 2].data(), se_pro::C,
                eng->dxbBuf, eng->dxaBuf, eng->dPadBuf,
                eng->gradArrs[o + 2].data(), eng->gradArrs[o + 3].data()
            );
            for (int i = 0; i < se_pro::C * se_pro::HW; ++i) {
                if (bc.xa[i] <= 0.0f) eng->dxaBuf[i] = 0.0f;
            }
            se_pro::conv3x3BackwardPadded(
                bc.padIn, se_pro::C, eng->weights[o + 0].data(), se_pro::C,
                eng->dxaBuf, eng->dNextBuf, eng->dPadBuf,
                eng->gradArrs[o + 0].data(), eng->gradArrs[o + 1].data()
            );
            std::memcpy(eng->dCurBuf, eng->dNextBuf, sizeof(eng->dCurBuf));
        }

        // 4. Stem Backward
        for (int i = 0; i < se_pro::C * se_pro::HW; ++i) {
            if (eng->x0Buf[i] <= 0.0f) eng->dCurBuf[i] = 0.0f;
        }
        std::memset(eng->dxDummyBuf, 0, sizeof(eng->dxDummyBuf));
        se_pro::conv3x3BackwardPadded(
            eng->padX, se_pro::C_IN, eng->weights[0].data(), se_pro::C,
            eng->dCurBuf, eng->dxDummyBuf, eng->dPadInDummy,
            eng->gradArrs[0].data(), eng->gradArrs[1].data()
        );
    }

    eng->stepCount++;
    eng->sessionSteps++;
    const float effLr = (eng->stepCount > eng->sessionSteps && eng->sessionSteps <= 64)
        ? (lr * (static_cast<float>(eng->sessionSteps) / 64.0f))
        : lr;
    const float b1Corr = static_cast<float>(1.0 - std::pow(0.9, eng->sessionSteps));
    const float b2Corr = static_cast<float>(1.0 - std::pow(0.999, eng->sessionSteps));

    for (int k = 0; k < se_pro::NUM_W; ++k) {
        se_pro::adamUpdate(
            eng->weights[k].data(), eng->gradArrs[k].data(),
            eng->mArrs[k].data(), eng->vArrs[k].data(),
            se_pro::WEIGHT_SIZES[k], effLr, se_pro::IS_WEIGHT[k] ? 1e-4f : 0.0f, b1Corr, b2Corr
        );
    }

    float res[3] = {totalVLoss * invB, totalPLoss * invB, static_cast<float>(eng->stepCount)};
    jfloatArray jOut = env->NewFloatArray(3);
    env->SetFloatArrayRegion(jOut, 0, 3, res);
    return jOut;
}

} // extern "C"
