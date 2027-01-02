#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define USE_NEON 1
#else
#define USE_NEON 0
#endif

namespace {

constexpr int C_IN = 16;
constexpr int C = 20;
constexpr int H = 8;
constexpr int W = 8;
constexpr int HW = 64;
constexpr int PAD_W = 10;
constexpr int PAD_HW = 100;
constexpr int P_CH = 4;
constexpr int P_FLAT = P_CH * HW; // 256
constexpr int V_CH = 2;
constexpr int V_FLAT = V_CH * HW; // 128
constexpr int V_HID = 48;
constexpr int POL_DIM = 4096;
constexpr int NUM_WEIGHT_ARRS = 20;

constexpr int WEIGHT_SIZES[NUM_WEIGHT_ARRS] = {
    C * C_IN * 9, C,          // 0: wStem, 1: bStem
    C * C * 9, C,             // 2: w1a,   3: b1a
    C * C * 9, C,             // 4: w1b,   5: b1b
    C * C * 9, C,             // 6: w2a,   7: b2a
    C * C * 9, C,             // 8: w2b,   9: b2b
    P_CH * C, P_CH,           // 10: wPConv, 11: bPConv
    POL_DIM * P_FLAT, POL_DIM,// 12: wp,     13: bp
    V_CH * C, V_CH,           // 14: wVConv, 15: bVConv
    V_HID * V_FLAT, V_HID,    // 16: wv1,    17: bv1
    V_HID, 1                  // 18: wv2,    19: bv2
};

constexpr bool IS_WEIGHT[NUM_WEIGHT_ARRS] = {
    true, false, true, false, true, false, true, false, true, false,
    true, false, true, false, true, false, true, false, true, false
};

struct ResNetEngine {
    std::mutex mtx;
    int stepCount = 0;
    int sessionSteps = 0;

    std::vector<float> weights[NUM_WEIGHT_ARRS];
    std::vector<float> mArrs[NUM_WEIGHT_ARRS];
    std::vector<float> vArrs[NUM_WEIGHT_ARRS];
    std::vector<float> gradArrs[NUM_WEIGHT_ARRS];
    std::vector<int> actionSteps;

    // Scratch buffers
    float padX[C_IN * PAD_HW];
    float padX0[C * PAD_HW];
    float padX1a[C * PAD_HW];
    float padX1[C * PAD_HW];
    float padX2a[C * PAD_HW];

    float xBuf[C_IN * HW];
    float x0Buf[C * HW];
    float x1aBuf[C * HW];
    float x1Buf[C * HW];
    float x2aBuf[C * HW];
    float x2Buf[C * HW];
    float pFeatBuf[P_FLAT];
    float vFeatBuf[V_FLAT];
    float vhBuf[V_HID];

    float dPadBuf[C * PAD_HW];
    float dPadInDummy[C_IN * PAD_HW];
    float dvhBuf[V_HID];
    float dvFeatBuf[V_FLAT];
    float dpFeatBuf[P_FLAT];
    float dx2Buf[C * HW];
    float dx2bBuf[C * HW];
    float dx2aBuf[C * HW];
    float dx1Buf[C * HW];
    float dx1bBuf[C * HW];
    float dx1aBuf[C * HW];
    float dx0Buf[C * HW];
    float dxDummyBuf[C_IN * HW];

    std::vector<float> pLogitsBuf;
    uint8_t touchedFlags[POL_DIM];
    int touchedList[POL_DIM];

    ResNetEngine() : actionSteps(POL_DIM, 0), pLogitsBuf(256, 0.0f) {
        for (int i = 0; i < NUM_WEIGHT_ARRS; ++i) {
            weights[i].assign(WEIGHT_SIZES[i], 0.0f);
            mArrs[i].assign(WEIGHT_SIZES[i], 0.0f);
            vArrs[i].assign(WEIGHT_SIZES[i], 0.0f);
            gradArrs[i].assign(WEIGHT_SIZES[i], 0.0f);
        }
        std::memset(touchedFlags, 0, sizeof(touchedFlags));
    }

    void resetMoments() {
        stepCount = 0;
        sessionSteps = 0;
        std::fill(actionSteps.begin(), actionSteps.end(), 0);
        for (int i = 0; i < NUM_WEIGHT_ARRS; ++i) {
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

void conv3x3ForwardPadded(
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

#if USE_NEON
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
#if USE_NEON
            const float32x4_t vzero = vdupq_n_f32(0.0f);
            for (int sq = 0; sq < HW; sq += 4) {
                vst1q_f32(outC + sq, vmaxq_f32(vld1q_f32(outC + sq), vzero));
            }
#else
            for (int sq = 0; sq < HW; ++sq) {
                if (outC[sq] < 0.0f) outC[sq] = 0.0f;
            }
#endif
        }
    }
}

void conv3x3BackwardPadded(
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

#if USE_NEON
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

                // dPadTmp updates across overlapping 4-wide chunks: accumulate sequentially per row offset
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
                float tmp[4];
                vst1q_f32(tmp, v);
                return tmp[0] + tmp[1] + tmp[2] + tmp[3];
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
            for (int c = 0; c < W; ++c) {
                dRow[c] += pRow[c];
            }
        }
    }
}

void conv1x1Forward(
    const float* __restrict__ inp, int cIn,
    const float* __restrict__ w, const float* __restrict__ b, int cOut,
    float* __restrict__ out
) {
    for (int co = 0; co < cOut; ++co) {
        float* outC = out + co * HW;
        const float bias = b[co];
        for (int sq = 0; sq < HW; ++sq) outC[sq] = bias;
        const float* wCo = w + co * cIn;
        for (int ci = 0; ci < cIn; ++ci) {
            const float wt = wCo[ci];
            const float* inC = inp + ci * HW;
            for (int sq = 0; sq < HW; ++sq) {
                outC[sq] += inC[sq] * wt;
            }
        }
        for (int sq = 0; sq < HW; ++sq) {
            if (outC[sq] < 0.0f) outC[sq] = 0.0f;
        }
    }
}

void conv1x1Backward(
    const float* __restrict__ inp, int cIn,
    const float* __restrict__ w, int cOut,
    const float* __restrict__ dOut, float* __restrict__ dIn,
    float* __restrict__ gw, float* __restrict__ gb
) {
    for (int co = 0; co < cOut; ++co) {
        const float* dOutC = dOut + co * HW;
        float bSum = 0.0f;
        for (int sq = 0; sq < HW; ++sq) bSum += dOutC[sq];
        gb[co] += bSum;
        const float* wCo = w + co * cIn;
        float* gwCo = gw + co * cIn;
        for (int ci = 0; ci < cIn; ++ci) {
            const float wt = wCo[ci];
            const float* inC = inp + ci * HW;
            float* dInC = dIn + ci * HW;
            float gSum = 0.0f;
            for (int sq = 0; sq < HW; ++sq) {
                const float go = dOutC[sq];
                if (go != 0.0f) {
                    gSum += go * inC[sq];
                    dInC[sq] += go * wt;
                }
            }
            gwCo[ci] += gSum;
        }
    }
}

inline float dotNeon256(const float* __restrict__ a, const float* __restrict__ b, int len) {
#if USE_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (int j = 0; j < len; j += 16) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + j),      vld1q_f32(b + j));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + j + 4),  vld1q_f32(b + j + 4));
        acc2 = vmlaq_f32(acc2, vld1q_f32(a + j + 8),  vld1q_f32(b + j + 8));
        acc3 = vmlaq_f32(acc3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    float tmp[4];
    vst1q_f32(tmp, acc0);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
#else
    float s = 0.0f;
    for (int j = 0; j < len; ++j) s += a[j] * b[j];
    return s;
#endif
}

void forwardTrunk(ResNetEngine* eng, const int* activeIndices, int activeCount) {
    decodePlanes(activeIndices, activeCount, eng->xBuf);

    padPlanes(eng->xBuf, C_IN, eng->padX);
    conv3x3ForwardPadded(eng->padX, C_IN, eng->weights[0].data(), eng->weights[1].data(), C, eng->x0Buf, true);

    padPlanes(eng->x0Buf, C, eng->padX0);
    conv3x3ForwardPadded(eng->padX0, C, eng->weights[2].data(), eng->weights[3].data(), C, eng->x1aBuf, true);
    padPlanes(eng->x1aBuf, C, eng->padX1a);
    conv3x3ForwardPadded(eng->padX1a, C, eng->weights[4].data(), eng->weights[5].data(), C, eng->x1Buf, false);
    for (int i = 0; i < C * HW; ++i) {
        const float s = eng->x1Buf[i] + eng->x0Buf[i];
        eng->x1Buf[i] = s > 0.0f ? s : 0.0f;
    }

    padPlanes(eng->x1Buf, C, eng->padX1);
    conv3x3ForwardPadded(eng->padX1, C, eng->weights[6].data(), eng->weights[7].data(), C, eng->x2aBuf, true);
    padPlanes(eng->x2aBuf, C, eng->padX2a);
    conv3x3ForwardPadded(eng->padX2a, C, eng->weights[8].data(), eng->weights[9].data(), C, eng->x2Buf, false);
    for (int i = 0; i < C * HW; ++i) {
        const float s = eng->x2Buf[i] + eng->x1Buf[i];
        eng->x2Buf[i] = s > 0.0f ? s : 0.0f;
    }
}

void adamUpdate(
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
        const float mHat = m[i] / b1Corr;
        const float vHat = v[i] / b2Corr;
        w[i] -= lr * mHat / (std::sqrt(vHat) + 1e-8f);
    }
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_createHandle(JNIEnv*, jclass) {
    auto* eng = new ResNetEngine();
    return reinterpret_cast<jlong>(eng);
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_destroyHandle(JNIEnv*, jclass, jlong handle) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
    delete eng;
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_setStepCount(JNIEnv*, jclass, jlong handle, jint steps) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    eng->stepCount = steps;
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_resetMoments(JNIEnv*, jclass, jlong handle) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    eng->resetMoments();
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_syncWeightsToNative(
    JNIEnv* env, jclass, jlong handle, jobjectArray weightArrays, jint steps, jboolean resetMomentsFlag
) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    if (resetMomentsFlag) eng->resetMoments();
    eng->stepCount = steps;

    for (int i = 0; i < NUM_WEIGHT_ARRS; ++i) {
        auto arr = reinterpret_cast<jfloatArray>(env->GetObjectArrayElement(weightArrays, i));
        const jsize len = env->GetArrayLength(arr);
        const int copyLen = std::min<int>(len, WEIGHT_SIZES[i]);
        env->GetFloatArrayRegion(arr, 0, copyLen, eng->weights[i].data());
        env->DeleteLocalRef(arr);
    }
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_syncWeightsFromNative(
    JNIEnv* env, jclass, jlong handle, jobjectArray weightArrays
) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);
    for (int i = 0; i < NUM_WEIGHT_ARRS; ++i) {
        auto arr = reinterpret_cast<jfloatArray>(env->GetObjectArrayElement(weightArrays, i));
        const jsize len = env->GetArrayLength(arr);
        const int copyLen = std::min<int>(len, WEIGHT_SIZES[i]);
        env->SetFloatArrayRegion(arr, 0, copyLen, eng->weights[i].data());
        env->DeleteLocalRef(arr);
    }
}

JNIEXPORT void JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_cloneState(
    JNIEnv*, jclass, jlong srcHandle, jlong dstHandle
) {
    auto* src = reinterpret_cast<ResNetEngine*>(srcHandle);
    auto* dst = reinterpret_cast<ResNetEngine*>(dstHandle);
    if (src == dst) return;
    std::scoped_lock lock(src->mtx, dst->mtx);
    dst->stepCount = src->stepCount;
    for (int i = 0; i < NUM_WEIGHT_ARRS; ++i) {
        std::memcpy(dst->weights[i].data(), src->weights[i].data(), sizeof(float) * WEIGHT_SIZES[i]);
    }
}

JNIEXPORT jfloatArray JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_evaluate(
    JNIEnv* env, jclass, jlong handle, jintArray jActive, jintArray jLegal
) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
    std::lock_guard<std::mutex> lock(eng->mtx);

    const jsize activeLen = env->GetArrayLength(jActive);
    const jsize legalLen = env->GetArrayLength(jLegal);

    std::vector<int> active(activeLen);
    if (activeLen > 0) env->GetIntArrayRegion(jActive, 0, activeLen, active.data());
    std::vector<int> legal(legalLen);
    if (legalLen > 0) env->GetIntArrayRegion(jLegal, 0, legalLen, legal.data());

    forwardTrunk(eng, active.data(), activeLen);

    // Value Head
    conv1x1Forward(eng->x2Buf, C, eng->weights[14].data(), eng->weights[15].data(), V_CH, eng->vFeatBuf);
    const float* wv1 = eng->weights[16].data();
    const float* bv1 = eng->weights[17].data();
    const float* wv2 = eng->weights[18].data();
    const float bv2 = eng->weights[19][0];
    for (int i = 0; i < V_HID; ++i) {
        const float s = bv1[i] + dotNeon256(wv1 + i * V_FLAT, eng->vFeatBuf, V_FLAT);
        eng->vhBuf[i] = s > 0.0f ? s : 0.0f;
    }
    float vLogit = bv2;
    for (int j = 0; j < V_HID; ++j) vLogit += wv2[j] * eng->vhBuf[j];
    const float value = std::tanh(vLogit);

    std::vector<float> out(1 + legalLen, 0.0f);
    out[0] = value;

    if (legalLen > 0) {
        conv1x1Forward(eng->x2Buf, C, eng->weights[10].data(), eng->weights[11].data(), P_CH, eng->pFeatBuf);
        const float* wp = eng->weights[12].data();
        const float* bp = eng->weights[13].data();

        float maxL = -1e30f;
        for (int k = 0; k < legalLen; ++k) {
            const int a = legal[k];
            const float s = (a >= 0 && a < POL_DIM)
                ? (bp[a] + dotNeon256(wp + a * P_FLAT, eng->pFeatBuf, P_FLAT))
                : 0.0f;
            out[1 + k] = s;
            if (s > maxL) maxL = s;
        }
        float sumExp = 0.0f;
        for (int k = 0; k < legalLen; ++k) {
            const float e = std::exp(out[1 + k] - maxL);
            out[1 + k] = e;
            sumExp += e;
        }
        const float inv = 1.0f / (sumExp > 0.0f ? sumExp : 1.0f);
        for (int k = 0; k < legalLen; ++k) out[1 + k] *= inv;
    }

    jfloatArray jOut = env->NewFloatArray(1 + legalLen);
    env->SetFloatArrayRegion(jOut, 0, 1 + legalLen, out.data());
    return jOut;
}

JNIEXPORT jfloatArray JNICALL
Java_com_jassilpt_alphazerochess_ai_ResNetNative_trainBatch(
    JNIEnv* env, jclass, jlong handle,
    jint bs,
    jintArray jFlatActive, jintArray jActiveOffsets,
    jintArray jFlatLegal, jintArray jLegalOffsets,
    jfloatArray jFlatTargetPi, jfloatArray jTargetZ,
    jfloat lr
) {
    auto* eng = reinterpret_cast<ResNetEngine*>(handle);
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

    for (int k = 0; k < NUM_WEIGHT_ARRS; ++k) {
        if (k != 12 && k != 13) {
            std::fill(eng->gradArrs[k].begin(), eng->gradArrs[k].end(), 0.0f);
        }
    }

    int touchedCount = 0;
    float totalVLoss = 0.0f;
    float totalPLoss = 0.0f;

    float* wv1 = eng->weights[16].data();
    const float* bv1 = eng->weights[17].data();
    float* wv2 = eng->weights[18].data();
    const float bv2 = eng->weights[19][0];
    float* gwv1 = eng->gradArrs[16].data();
    float* gbv1 = eng->gradArrs[17].data();
    float* gwv2 = eng->gradArrs[18].data();
    float* gbv2 = eng->gradArrs[19].data();

    const float* wp = eng->weights[12].data();
    const float* bp = eng->weights[13].data();
    float* gwp = eng->gradArrs[12].data();
    float* gbp = eng->gradArrs[13].data();

    for (int sIdx = 0; sIdx < bs; ++sIdx) {
        const int aStart = activeOffsets[sIdx];
        const int aCount = activeOffsets[sIdx + 1] - aStart;
        forwardTrunk(eng, flatActive.data() + aStart, aCount);

        // Value forward
        conv1x1Forward(eng->x2Buf, C, eng->weights[14].data(), eng->weights[15].data(), V_CH, eng->vFeatBuf);
        for (int i = 0; i < V_HID; ++i) {
            const float s = bv1[i] + dotNeon256(wv1 + i * V_FLAT, eng->vFeatBuf, V_FLAT);
            eng->vhBuf[i] = s > 0.0f ? s : 0.0f;
        }
        float vLogit = bv2;
        for (int j = 0; j < V_HID; ++j) vLogit += wv2[j] * eng->vhBuf[j];
        const float vPred = std::tanh(vLogit);
        const float vErr = vPred - targetZ[sIdx];
        totalVLoss += vErr * vErr;

        // Value backward
        const float dvLogit = (2.0f * vErr * (1.0f - vPred * vPred)) / bs;
        gbv2[0] += dvLogit;
        std::memset(eng->dvhBuf, 0, sizeof(eng->dvhBuf));
        for (int j = 0; j < V_HID; ++j) {
            gwv2[j] += dvLogit * eng->vhBuf[j];
            if (eng->vhBuf[j] > 0.0f) eng->dvhBuf[j] = dvLogit * wv2[j];
        }
        std::memset(eng->dvFeatBuf, 0, sizeof(eng->dvFeatBuf));
        for (int i = 0; i < V_HID; ++i) {
            const float dv = eng->dvhBuf[i];
            if (dv == 0.0f) continue;
            gbv1[i] += dv;
            float* gwv1Row = gwv1 + i * V_FLAT;
            const float* wv1Row = wv1 + i * V_FLAT;
            for (int j = 0; j < V_FLAT; ++j) {
                gwv1Row[j] += dv * eng->vFeatBuf[j];
                if (eng->vFeatBuf[j] > 0.0f) eng->dvFeatBuf[j] += dv * wv1Row[j];
            }
        }
        std::memset(eng->dx2Buf, 0, sizeof(eng->dx2Buf));
        conv1x1Backward(
            eng->x2Buf, C, eng->weights[14].data(), V_CH,
            eng->dvFeatBuf, eng->dx2Buf, eng->gradArrs[14].data(), eng->gradArrs[15].data()
        );

        // Policy forward & backward
        const int lStart = legalOffsets[sIdx];
        const int lCount = legalOffsets[sIdx + 1] - lStart;
        if (lCount > 0) {
            if (static_cast<int>(eng->pLogitsBuf.size()) < lCount) eng->pLogitsBuf.resize(lCount);
            conv1x1Forward(eng->x2Buf, C, eng->weights[10].data(), eng->weights[11].data(), P_CH, eng->pFeatBuf);
            float maxL = -1e30f;
            const int* legal = flatLegal.data() + lStart;
            const float* pi = flatTargetPi.data() + lStart;

            for (int k = 0; k < lCount; ++k) {
                const int a = legal[k];
                const float s = (a >= 0 && a < POL_DIM)
                    ? (bp[a] + dotNeon256(wp + a * P_FLAT, eng->pFeatBuf, P_FLAT))
                    : 0.0f;
                eng->pLogitsBuf[k] = s;
                if (s > maxL) maxL = s;
            }
            float sumExp = 0.0f;
            for (int k = 0; k < lCount; ++k) {
                const float e = std::exp(eng->pLogitsBuf[k] - maxL);
                eng->pLogitsBuf[k] = e;
                sumExp += e;
            }
            const float invSum = 1.0f / (sumExp > 0.0f ? sumExp : 1.0f);
            std::memset(eng->dpFeatBuf, 0, sizeof(eng->dpFeatBuf));

            for (int k = 0; k < lCount; ++k) {
                const float p = eng->pLogitsBuf[k] * invSum;
                if (pi[k] > 0.0f) totalPLoss -= pi[k] * std::log(p + 1e-8f);
                const float dLogit = (p - pi[k]) / bs;
                const int a = legal[k];
                if (a < 0 || a >= POL_DIM) continue;
                if (!eng->touchedFlags[a]) {
                    eng->touchedFlags[a] = 1;
                    eng->touchedList[touchedCount++] = a;
                }
                gbp[a] += dLogit;
                float* __restrict__ gwpRow = gwp + a * P_FLAT;
                const float* __restrict__ wpRow = wp + a * P_FLAT;
#if USE_NEON
                const float32x4_t vd = vdupq_n_f32(dLogit);
                for (int j = 0; j < P_FLAT; j += 4) {
                    const float32x4_t pf = vld1q_f32(eng->pFeatBuf + j);
                    vst1q_f32(gwpRow + j, vmlaq_f32(vld1q_f32(gwpRow + j), vd, pf));
                    // Masked ReLU grad for pFeat: mask pf > 0
                    const uint32x4_t mask = vcgtq_f32(pf, vdupq_n_f32(0.0f));
                    const float32x4_t wv = vld1q_f32(wpRow + j);
                    const float32x4_t add = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(vd, wv)), mask));
                    vst1q_f32(eng->dpFeatBuf + j, vaddq_f32(vld1q_f32(eng->dpFeatBuf + j), add));
                }
#else
                for (int j = 0; j < P_FLAT; ++j) {
                    const float pf = eng->pFeatBuf[j];
                    if (pf != 0.0f) {
                        gwpRow[j] += dLogit * pf;
                        eng->dpFeatBuf[j] += dLogit * wpRow[j];
                    }
                }
#endif
            }
            conv1x1Backward(
                eng->x2Buf, C, eng->weights[10].data(), P_CH,
                eng->dpFeatBuf, eng->dx2Buf, eng->gradArrs[10].data(), eng->gradArrs[11].data()
            );
        }

        // Backward ResBlock 2
        for (int i = 0; i < C * HW; ++i) eng->dx2bBuf[i] = eng->x2Buf[i] > 0.0f ? eng->dx2Buf[i] : 0.0f;
        std::memcpy(eng->dx1Buf, eng->dx2bBuf, sizeof(eng->dx1Buf));
        std::memset(eng->dx2aBuf, 0, sizeof(eng->dx2aBuf));
        conv3x3BackwardPadded(
            eng->padX2a, C, eng->weights[8].data(), C,
            eng->dx2bBuf, eng->dx2aBuf, eng->dPadBuf, eng->gradArrs[8].data(), eng->gradArrs[9].data()
        );
        for (int i = 0; i < C * HW; ++i) if (eng->x2aBuf[i] <= 0.0f) eng->dx2aBuf[i] = 0.0f;
        conv3x3BackwardPadded(
            eng->padX1, C, eng->weights[6].data(), C,
            eng->dx2aBuf, eng->dx1Buf, eng->dPadBuf, eng->gradArrs[6].data(), eng->gradArrs[7].data()
        );

        // Backward ResBlock 1
        for (int i = 0; i < C * HW; ++i) eng->dx1bBuf[i] = eng->x1Buf[i] > 0.0f ? eng->dx1Buf[i] : 0.0f;
        std::memcpy(eng->dx0Buf, eng->dx1bBuf, sizeof(eng->dx0Buf));
        std::memset(eng->dx1aBuf, 0, sizeof(eng->dx1aBuf));
        conv3x3BackwardPadded(
            eng->padX1a, C, eng->weights[4].data(), C,
            eng->dx1bBuf, eng->dx1aBuf, eng->dPadBuf, eng->gradArrs[4].data(), eng->gradArrs[5].data()
        );
        for (int i = 0; i < C * HW; ++i) if (eng->x1aBuf[i] <= 0.0f) eng->dx1aBuf[i] = 0.0f;
        conv3x3BackwardPadded(
            eng->padX0, C, eng->weights[2].data(), C,
            eng->dx1aBuf, eng->dx0Buf, eng->dPadBuf, eng->gradArrs[2].data(), eng->gradArrs[3].data()
        );

        // Backward Stem
        for (int i = 0; i < C * HW; ++i) if (eng->x0Buf[i] <= 0.0f) eng->dx0Buf[i] = 0.0f;
        std::memset(eng->dxDummyBuf, 0, sizeof(eng->dxDummyBuf));
        conv3x3BackwardPadded(
            eng->padX, C_IN, eng->weights[0].data(), C,
            eng->dx0Buf, eng->dxDummyBuf, eng->dPadInDummy, eng->gradArrs[0].data(), eng->gradArrs[1].data()
        );
    }

    eng->stepCount++;
    eng->sessionSteps++;
    const float effLr = (eng->stepCount > eng->sessionSteps && eng->sessionSteps <= 64)
        ? (lr * (static_cast<float>(eng->sessionSteps) / 64.0f))
        : lr;
    const float b1Corr = static_cast<float>(1.0 - std::pow(0.9, eng->sessionSteps));
    const float b2Corr = static_cast<float>(1.0 - std::pow(0.999, eng->sessionSteps));

    for (int k = 0; k < NUM_WEIGHT_ARRS; ++k) {
        if (k == 12 || k == 13) continue;
        adamUpdate(
            eng->weights[k].data(), eng->gradArrs[k].data(),
            eng->mArrs[k].data(), eng->vArrs[k].data(),
            WEIGHT_SIZES[k], effLr, IS_WEIGHT[k] ? 1e-4f : 0.0f, b1Corr, b2Corr
        );
    }

    // Sparse Adam for touched policy head actions & zero gradients
    float* wpMut = eng->weights[12].data();
    float* bpMut = eng->weights[13].data();
    float* mWp = eng->mArrs[12].data();
    float* vWp = eng->vArrs[12].data();
    float* mBp = eng->mArrs[13].data();
    float* vBp = eng->vArrs[13].data();

    for (int idx = 0; idx < touchedCount; ++idx) {
        const int a = eng->touchedList[idx];
        const int aStep = ++eng->actionSteps[a];
        const float ab1 = static_cast<float>(1.0 - std::pow(0.9, aStep));
        const float ab2 = static_cast<float>(1.0 - std::pow(0.999, aStep));

        float gbVal = gbp[a];
        if (gbVal > 1.0f) gbVal = 1.0f;
        else if (gbVal < -1.0f) gbVal = -1.0f;
        mBp[a] = 0.9f * mBp[a] + 0.1f * gbVal;
        vBp[a] = 0.999f * vBp[a] + 0.001f * gbVal * gbVal;
        bpMut[a] -= effLr * (mBp[a] / ab1) / (std::sqrt(vBp[a] / ab2) + 1e-8f);
        gbp[a] = 0.0f;

        const int off = a * P_FLAT;
        for (int j = 0; j < P_FLAT; ++j) {
            const int pIdx = off + j;
            float gwVal = gwp[pIdx] + 1e-4f * wpMut[pIdx];
            if (gwVal > 1.0f) gwVal = 1.0f;
            else if (gwVal < -1.0f) gwVal = -1.0f;
            mWp[pIdx] = 0.9f * mWp[pIdx] + 0.1f * gwVal;
            vWp[pIdx] = 0.999f * vWp[pIdx] + 0.001f * gwVal * gwVal;
            wpMut[pIdx] -= effLr * (mWp[pIdx] / ab1) / (std::sqrt(vWp[pIdx] / ab2) + 1e-8f);
            gwp[pIdx] = 0.0f;
        }
        eng->touchedFlags[a] = 0;
    }

    float res[3] = {
        totalVLoss / bs,
        totalPLoss / bs,
        static_cast<float>(eng->stepCount)
    };
    jfloatArray jOut = env->NewFloatArray(3);
    env->SetFloatArrayRegion(jOut, 0, 3, res);
    return jOut;
}

} // extern "C"

#include "se_resnet_pro_native.hpp"
