#include <Wire.h>
#include "MAX30105.h"
#include <arduinoFFT.h>
#include <math.h>
#include "esp_system.h"

MAX30105 particleSensor;

// ---------- Pins ----------
static constexpr int SDA_PIN = 21;
static constexpr int SCL_PIN = 22;

// ---------- Capture Config ----------
static constexpr uint16_t SAMPLE_RATE_HZ = 50;
static constexpr uint16_t CAPTURE_SEC = 20;
static constexpr uint16_t N_SAMPLES = SAMPLE_RATE_HZ * CAPTURE_SEC;
static constexpr uint16_t FFT_SIZE = 1024;
static constexpr uint32_t IR_FINGER_THRESHOLD = 18000;
static constexpr float PPG_EPS = 1e-9f;
static constexpr int MAX_PEAKS = 120;

static constexpr float MIN_PEAK_DIST_SEC = 0.33f;
static constexpr float PEAK_THR_Z = 0.55f;
static constexpr float MIN_PEAK_PROM_Z = 0.18f;
static constexpr float HR_MIN_BPM = 42.0f;
static constexpr float HR_MAX_BPM = 180.0f;
static constexpr float RR_MIN_SEC = 60.0f / HR_MAX_BPM;
static constexpr float RR_MAX_SEC = 60.0f / HR_MIN_BPM;
static constexpr int WARMUP_SAMPLES = SAMPLE_RATE_HZ * 2;
// Match local stable sketch first. If brownout still happens, reduce to 0x1A.
static constexpr uint8_t SENSOR_LED_AMPLITUDE = 0x2A;

// ---------- Buffers ----------
static float redRaw[N_SAMPLES];
static float irRaw[N_SAMPLES];
static float redFilt[N_SAMPLES];
static float irFilt[N_SAMPLES];
static float irNorm[N_SAMPLES];
static float irNormSmooth[N_SAMPLES];

static float vReal[FFT_SIZE];
static float vImag[FFT_SIZE];
static int peakIdx[MAX_PEAKS];

struct BeatFeatures {
  float hrBpm = NAN;
  float ampCV = NAN;
  float rrCV = NAN;
  float pulseWidthMeanSec = NAN;
  float pulseWidthCV = NAN;
  float dicroticPromMean = NAN;
  float beatPeriodSec = NAN;
  float systolicRiseSec = NAN;
  float pulseRegularity = NAN;
  int lastSystoleIndex = -1;
  int beatsUsed = 0;
};

struct PPGFeatures {
  float acdcRed = NAN;
  float acdcIR = NAN;
  float redIRRatio = NAN;
  float pulseAmpVar = NAN;
  float heartRate = NAN;
  float dicroticProm = NAN;
  float pulseWidthMs = NAN;
  float entropyNorm = NAN;
  float beatToBeatVar = NAN;
  float spectralBandRatio = NAN;
  float spectralHFtoBand = NAN;
  float morphDistortion = NAN;
  float HOSI = NAN;
  float beatPeriodSec = NAN;
  float systolicRiseSec = NAN;
  float pulseRegularity = NAN;
  uint32_t captureStartMs = 0;
  uint32_t lastSystoleStartMs = 0;
  int beatsUsed = 0;
  bool valid = false;
};

struct AutoCorrPeriod {
  float periodSec = NAN;
  float regularity = NAN;
};

float medianf(float *x, int n) {
  if (n <= 0) return NAN;
  for (int i = 0; i < n - 1; i++) {
    for (int j = i + 1; j < n; j++) {
      if (x[j] < x[i]) {
        float t = x[i];
        x[i] = x[j];
        x[j] = t;
      }
    }
  }
  if (n % 2 == 1) return x[n / 2];
  return 0.5f * (x[(n / 2) - 1] + x[n / 2]);
}

AutoCorrPeriod estimatePeriodAutocorr(const float *sig, int n, float fs) {
  AutoCorrPeriod out;
  if (n < 20 || fs <= 1.0f) return out;

  int minLag = (int)(0.30f * fs);  // ~200 BPM upper
  int maxLag = (int)(1.60f * fs);  // ~37 BPM lower
  if (minLag < 2) minLag = 2;
  if (maxLag >= n - 2) maxLag = n - 3;
  if (maxLag <= minLag) return out;

  float mean = meanf(sig, n);
  double var = 0.0;
  for (int i = 0; i < n; i++) {
    double d = (double)sig[i] - mean;
    var += d * d;
  }
  if (var < 1e-8) return out;

  float bestCorr = -1.0f;
  int bestLag = -1;
  for (int lag = minLag; lag <= maxLag; lag++) {
    double num = 0.0;
    double den1 = 0.0;
    double den2 = 0.0;
    int count = n - lag;
    for (int i = 0; i < count; i++) {
      double a = (double)sig[i] - mean;
      double b = (double)sig[i + lag] - mean;
      num += a * b;
      den1 += a * a;
      den2 += b * b;
    }
    double den = sqrt(den1 * den2) + 1e-12;
    float corr = (float)(num / den);
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }

  if (bestLag > 0 && bestCorr > 0.10f) {
    out.periodSec = (float)bestLag / fs;
    float reg = (bestCorr - 0.10f) / 0.70f;
    if (reg < 0.0f) reg = 0.0f;
    if (reg > 1.0f) reg = 1.0f;
    out.regularity = reg;
  }
  return out;
}

float clampf(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

float meanf(const float *x, int n) {
  if (n <= 0) return NAN;
  double s = 0.0;
  for (int i = 0; i < n; i++) s += x[i];
  return (float)(s / n);
}

float stdf(const float *x, int n) {
  if (n <= 1) return NAN;
  float m = meanf(x, n);
  double s2 = 0.0;
  for (int i = 0; i < n; i++) {
    double d = (double)x[i] - m;
    s2 += d * d;
  }
  return (float)sqrt(s2 / (n - 1));
}

float rmsf(const float *x, int n) {
  if (n <= 0) return NAN;
  double s2 = 0.0;
  for (int i = 0; i < n; i++) s2 += (double)x[i] * x[i];
  return (float)sqrt(s2 / n);
}

float cvf(const float *x, int n) {
  if (n <= 1) return NAN;
  float m = meanf(x, n);
  if (!isfinite(m) || fabsf(m) < PPG_EPS) return NAN;
  return stdf(x, n) / (fabsf(m) + PPG_EPS);
}

int findMinIndex(const float *x, int a, int b) {
  if (b < a) return a;
  int idx = a;
  float v = x[a];
  for (int i = a + 1; i <= b; i++) {
    if (x[i] < v) {
      v = x[i];
      idx = i;
    }
  }
  return idx;
}

int findMaxIndex(const float *x, int a, int b) {
  if (b < a) return a;
  int idx = a;
  float v = x[a];
  for (int i = a + 1; i <= b; i++) {
    if (x[i] > v) {
      v = x[i];
      idx = i;
    }
  }
  return idx;
}

void movingAverage(const float *in, float *out, int n, int win) {
  if (win < 1) win = 1;
  double run = 0.0;
  for (int i = 0; i < n; i++) {
    run += in[i];
    if (i - win >= 0) run -= in[i - win];
    int denom = (i + 1 < win) ? (i + 1) : win;
    out[i] = (float)(run / denom);
  }
}

void preprocessPPG(const float *raw, float *filtered, int n) {
  static float lp[N_SAMPLES];
  static float baseline[N_SAMPLES];
  movingAverage(raw, lp, n, 5);
  movingAverage(lp, baseline, n, 45);
  for (int i = 0; i < n; i++) filtered[i] = lp[i] - baseline[i];
}

float entropyNormalized(const float *x, int n) {
  const int BINS = 32;
  int hist[BINS];
  for (int i = 0; i < BINS; i++) hist[i] = 0;

  float mn = x[0], mx = x[0];
  for (int i = 1; i < n; i++) {
    if (x[i] < mn) mn = x[i];
    if (x[i] > mx) mx = x[i];
  }
  float span = mx - mn;
  if (span < PPG_EPS) return 0.0f;

  for (int i = 0; i < n; i++) {
    float p = (x[i] - mn) / (span + PPG_EPS);
    int b = (int)(p * BINS);
    if (b < 0) b = 0;
    if (b >= BINS) b = BINS - 1;
    hist[b]++;
  }

  float h = 0.0f;
  for (int i = 0; i < BINS; i++) {
    if (hist[i] > 0) {
      float p = (float)hist[i] / n;
      h -= p * logf(p);
    }
  }
  float hMax = logf((float)BINS);
  return (hMax > 0.0f) ? (h / hMax) : 0.0f;
}

float robustRRMean(const float *rr, int n, float &rrCv, int &nUsed) {
  rrCv = NAN;
  nUsed = 0;
  if (n < 2) return NAN;

  float v[MAX_PEAKS];
  int m = 0;
  for (int i = 0; i < n && m < MAX_PEAKS; i++) {
    if (isfinite(rr[i]) && rr[i] >= RR_MIN_SEC && rr[i] <= RR_MAX_SEC) {
      v[m++] = rr[i];
    }
  }
  if (m < 2) return NAN;

  float tmp[MAX_PEAKS];
  for (int i = 0; i < m; i++) tmp[i] = v[i];
  float med = medianf(tmp, m);

  float dev[MAX_PEAKS];
  for (int i = 0; i < m; i++) dev[i] = fabsf(v[i] - med);
  float mad = medianf(dev, m);
  float spread = fmaxf(1.4826f * mad, 0.06f * med);
  float lo = fmaxf(RR_MIN_SEC, med - 2.5f * spread);
  float hi = fminf(RR_MAX_SEC, med + 2.5f * spread);

  float inlier[MAX_PEAKS];
  int k = 0;
  for (int i = 0; i < m && k < MAX_PEAKS; i++) {
    if (v[i] >= lo && v[i] <= hi) inlier[k++] = v[i];
  }
  if (k < 2) {
    for (int i = 0; i < m; i++) inlier[i] = v[i];
    k = m;
  }
  rrCv = cvf(inlier, k);
  nUsed = k;
  return meanf(inlier, k);
}

int detectPeaksAdaptive(const float *x, int n, float thr, int minDist, float minProm, int *out, int maxOut) {
  int count = 0;
  int last = -minDist;
  const int win = 4;
  for (int i = win; i < n - win; i++) {
    if (x[i] < thr) continue;

    bool isPeak = true;
    for (int k = 1; k <= win; k++) {
      if (x[i] < x[i - k] || x[i] < x[i + k]) {
        isPeak = false;
        break;
      }
    }
    if (!isPeak) continue;

    float localMin = x[i - 1];
    for (int k = -win; k <= win; k++) {
      if (k == 0) continue;
      if (x[i + k] < localMin) localMin = x[i + k];
    }
    float prom = x[i] - localMin;
    if (prom < minProm) continue;

    if (i - last >= minDist) {
      if (count < maxOut) out[count++] = i;
      last = i;
    } else if (count > 0 && x[i] > x[out[count - 1]]) {
      out[count - 1] = i;
      last = i;
    }
  }
  return count;
}

BeatFeatures extractBeatFeatures(const float *sig, const int *pks, int pkCount) {
  BeatFeatures bf;
  if (pkCount < 3) return bf;

  float rr[MAX_PEAKS];
  float amp[MAX_PEAKS];
  float width[MAX_PEAKS];
  float notchProm[MAX_PEAKS];
  float riseSec[MAX_PEAKS];
  int nRR = 0, nAmp = 0, nWidth = 0, nNotch = 0, nRise = 0;

  for (int i = 1; i < pkCount; i++) {
    float rrSec = (pks[i] - pks[i - 1]) / (float)SAMPLE_RATE_HZ;
    if (rrSec >= RR_MIN_SEC && rrSec <= RR_MAX_SEC && nRR < MAX_PEAKS) rr[nRR++] = rrSec;
  }

  for (int k = 1; k < pkCount - 1; k++) {
    int prevP = pks[k - 1];
    int p = pks[k];
    int nextP = pks[k + 1];

    int troughL = findMinIndex(sig, prevP, p);
    int troughR = findMinIndex(sig, p, nextP);
    bf.lastSystoleIndex = troughL;

    float A = sig[p] - sig[troughL];
    if (A <= PPG_EPS) continue;
    if (nAmp < MAX_PEAKS) amp[nAmp++] = A;

    float rrLocal = (float)(p - prevP) / SAMPLE_RATE_HZ;
    float riseLocal = (float)(p - troughL) / SAMPLE_RATE_HZ;
    // Keep physiologically plausible upstroke fraction only.
    if (rrLocal > 0.2f && rrLocal < 2.5f) {
      float lo = 0.05f * rrLocal;
      float hi = 0.70f * rrLocal;
      if (riseLocal >= lo && riseLocal <= hi && nRise < MAX_PEAKS) {
        riseSec[nRise++] = riseLocal;
      }
    }

    float half = sig[troughL] + 0.5f * A;
    bool leftFound = false, rightFound = false;
    float leftX = troughL, rightX = troughR;

    for (int i = troughL; i < p; i++) {
      if (sig[i] <= half && sig[i + 1] > half) {
        float den = (sig[i + 1] - sig[i]);
        float frac = (fabsf(den) < PPG_EPS) ? 0.0f : (half - sig[i]) / den;
        leftX = i + frac;
        leftFound = true;
        break;
      }
    }
    for (int i = p; i < troughR; i++) {
      if (sig[i] >= half && sig[i + 1] < half) {
        float den = (sig[i] - sig[i + 1]);
        float frac = (fabsf(den) < PPG_EPS) ? 0.0f : (sig[i] - half) / den;
        rightX = i + frac;
        rightFound = true;
        break;
      }
    }
    if (leftFound && rightFound && rightX > leftX && nWidth < MAX_PEAKS) {
      width[nWidth++] = (rightX - leftX) / (float)SAMPLE_RATE_HZ;
    }

    int notchStart = p + 2;
    int notchEnd = troughR - 2;
    if (notchEnd > notchStart + 2) {
      int notch = findMinIndex(sig, notchStart, notchEnd);
      int dia = findMaxIndex(sig, notch + 1, troughR);
      float prom = (sig[dia] - sig[notch]) / (A + PPG_EPS);
      if (prom < 0.0f) prom = 0.0f;
      if (nNotch < MAX_PEAKS) notchProm[nNotch++] = prom;
    }
  }

  int rrUsed = 0;
  float rrCvRobust = NAN;
  float rrMean = robustRRMean(rr, nRR, rrCvRobust, rrUsed);
  if (isfinite(rrMean) && rrMean > PPG_EPS) {
    bf.hrBpm = 60.0f / rrMean;
    bf.beatPeriodSec = rrMean;
  }
  bf.rrCV = isfinite(rrCvRobust) ? rrCvRobust : cvf(rr, nRR);
  bf.ampCV = cvf(amp, nAmp);
  bf.pulseWidthMeanSec = meanf(width, nWidth);
  bf.pulseWidthCV = cvf(width, nWidth);
  bf.dicroticPromMean = meanf(notchProm, nNotch);
  bf.systolicRiseSec = meanf(riseSec, nRise);
  if (nRR >= 3) {
    float rrCopy[MAX_PEAKS];
    int m = nRR < MAX_PEAKS ? nRR : MAX_PEAKS;
    for (int i = 0; i < m; i++) rrCopy[i] = rr[i];
    float rrMed = medianf(rrCopy, m);

    float dev[MAX_PEAKS];
    for (int i = 0; i < m; i++) dev[i] = fabsf(rr[i] - rrMed);
    float mad = medianf(dev, m);
    float robustCv = (1.4826f * mad) / (rrMed + PPG_EPS);
    bf.pulseRegularity = clampf(expf(-robustCv / 0.12f), 0.0f, 1.0f);
  } else if (isfinite(bf.rrCV)) {
    bf.pulseRegularity = clampf(1.0f - (bf.rrCV / 0.35f), 0.0f, 1.0f);
  }
  bf.beatsUsed = (rrUsed > 0) ? ((nAmp < rrUsed) ? nAmp : rrUsed) : nAmp;
  return bf;
}

void spectralFeatures(const float *sig, int n, float &bandRatio, float &hfToBand, float &dominantHrBpm) {
  for (int i = 0; i < FFT_SIZE; i++) {
    vReal[i] = (i < n) ? (double)sig[i] : 0.0;
    vImag[i] = 0.0;
  }
  ArduinoFFT<float> FFT = ArduinoFFT<float>(vReal, vImag, FFT_SIZE, (float)SAMPLE_RATE_HZ);
  FFT.windowing(FFT_WIN_TYP_HAMMING, FFT_FORWARD);
  FFT.compute(FFT_FORWARD);
  FFT.complexToMagnitude();

  const double df = (double)SAMPLE_RATE_HZ / FFT_SIZE;
  double total = 0.0, band = 0.0, hf = 0.0;
  double domPow = 0.0;
  double domFreq = NAN;
  for (int i = 1; i < FFT_SIZE / 2; i++) {
    double f = i * df;
    double p = vReal[i] * vReal[i];
    if (f >= 0.4 && f <= 8.0) total += p;
    if (f >= 0.7 && f <= 3.5) band += p;
    if (f >= 4.0 && f <= 8.0) hf += p;
    if (f >= 0.7 && f <= 3.3 && p > domPow) {
      domPow = p;
      domFreq = f;
    }
  }
  bandRatio = (float)(band / (total + 1e-12));
  hfToBand = (float)(hf / (band + 1e-12));
  dominantHrBpm = isfinite(domFreq) ? (float)(60.0 * domFreq) : NAN;
}

void setSensorLEDEnabled(bool enabled) {
  uint8_t amp = enabled ? SENSOR_LED_AMPLITUDE : 0x00;
  particleSensor.setPulseAmplitudeRed(amp);
  particleSensor.setPulseAmplitudeIR(amp);
  particleSensor.setPulseAmplitudeGreen(0x00);
}

bool waitForFinger(uint32_t timeoutMs) {
  uint32_t t0 = millis();
  int stableCount = 0;
  while (millis() - t0 < timeoutMs) {
    particleSensor.check();
    while (particleSensor.available()) {
      uint32_t ir = particleSensor.getIR();
      particleSensor.nextSample();
      if (ir > IR_FINGER_THRESHOLD) {
        stableCount++;
        if (stableCount > (int)(SAMPLE_RATE_HZ / 2)) return true;
      } else {
        if (stableCount > 0) stableCount--;
      }
    }
    delay(1);
  }
  return false;
}

bool capturePPG(float *redOut, float *irOut, int nSamples, uint32_t timeoutMs) {
  int idx = 0;
  uint32_t t0 = millis();
  uint32_t tLog = t0;
  while (idx < nSamples) {
    particleSensor.check();
    while (particleSensor.available() && idx < nSamples) {
      redOut[idx] = (float)particleSensor.getRed();
      irOut[idx] = (float)particleSensor.getIR();
      particleSensor.nextSample();
      idx++;
    }
    if (millis() - tLog >= 1000) {
      Serial.printf("Captured: %d/%d\n", idx, nSamples);
      tLog = millis();
    }
    if (millis() - t0 > timeoutMs) {
      Serial.printf("Timeout: %d/%d samples\n", idx, nSamples);
      return false;
    }
    delay(1);
  }
  return true;
}

PPGFeatures computePPGFeatures(uint32_t captureStartMs) {
  PPGFeatures out;
  out.captureStartMs = captureStartMs;

  preprocessPPG(redRaw, redFilt, N_SAMPLES);
  preprocessPPG(irRaw, irFilt, N_SAMPLES);

  int startIdx = WARMUP_SAMPLES;
  if (startIdx > N_SAMPLES - 220) startIdx = 0;
  int nProc = N_SAMPLES - startIdx;
  const float *redSegRaw = &redRaw[startIdx];
  const float *irSegRaw = &irRaw[startIdx];
  const float *redSeg = &redFilt[startIdx];
  const float *irSeg = &irFilt[startIdx];

  float redDC = meanf(redSegRaw, nProc);
  float irDC = meanf(irSegRaw, nProc);
  float redAC = rmsf(redSeg, nProc);
  float irAC = rmsf(irSeg, nProc);

  out.acdcRed = redAC / (redDC + PPG_EPS);
  out.acdcIR = irAC / (irDC + PPG_EPS);
  out.redIRRatio = (redAC / (redDC + PPG_EPS)) / (irAC / (irDC + PPG_EPS));

  float irStd = stdf(irSeg, nProc);
  if (!isfinite(irStd) || irStd < PPG_EPS) irStd = 1.0f;
  for (int i = 0; i < nProc; i++) irNorm[i] = irSeg[i] / irStd;
  movingAverage(irNorm, irNormSmooth, nProc, 3);

  float zStd = stdf(irNormSmooth, nProc);
  if (!isfinite(zStd)) zStd = 1.0f;
  float zThr = clampf(0.18f + 0.35f * zStd, 0.22f, 0.75f);

  int minDist = (int)(MIN_PEAK_DIST_SEC * SAMPLE_RATE_HZ);
  int nPeaks = detectPeaksAdaptive(irNormSmooth, nProc, zThr, minDist, MIN_PEAK_PROM_Z, peakIdx, MAX_PEAKS);
  if (nPeaks < 5) nPeaks = detectPeaksAdaptive(irNormSmooth, nProc, 0.30f, minDist, 0.14f, peakIdx, MAX_PEAKS);
  if (nPeaks < 5) nPeaks = detectPeaksAdaptive(irNormSmooth, nProc, 0.20f, minDist, 0.10f, peakIdx, MAX_PEAKS);
  Serial.printf("DEBUG nPeaks=%d zThr=%.2f nProc=%d\n", nPeaks, zThr, nProc);

  BeatFeatures beat = extractBeatFeatures(irSeg, peakIdx, nPeaks);
  out.heartRate = beat.hrBpm;
  out.pulseAmpVar = beat.ampCV;
  out.dicroticProm = beat.dicroticPromMean;
  out.pulseWidthMs = beat.pulseWidthMeanSec * 1000.0f;
  out.beatPeriodSec = beat.beatPeriodSec;
  out.systolicRiseSec = beat.systolicRiseSec;
  out.pulseRegularity = beat.pulseRegularity;
  out.beatsUsed = beat.beatsUsed;
  if (beat.lastSystoleIndex >= 0) {
    int absIdx = startIdx + beat.lastSystoleIndex;
    out.lastSystoleStartMs = captureStartMs + (uint32_t)((1000.0f * absIdx) / SAMPLE_RATE_HZ);
  } else {
    out.lastSystoleStartMs = millis();
  }

  AutoCorrPeriod ac = estimatePeriodAutocorr(irSeg, nProc, (float)SAMPLE_RATE_HZ);
  float bandRatio, hfToBand, dominantHrBpm;
  spectralFeatures(irSeg, nProc, bandRatio, hfToBand, dominantHrBpm);

  if (!isfinite(out.beatPeriodSec) && isfinite(ac.periodSec)) out.beatPeriodSec = ac.periodSec;
  if (!isfinite(out.pulseRegularity) && isfinite(ac.regularity)) out.pulseRegularity = ac.regularity;
  if (!isfinite(out.heartRate)) {
    if (isfinite(out.beatPeriodSec) && out.beatPeriodSec > PPG_EPS) out.heartRate = 60.0f / out.beatPeriodSec;
    else if (isfinite(dominantHrBpm)) out.heartRate = dominantHrBpm;
  }
  if (isfinite(out.heartRate) && isfinite(dominantHrBpm)) {
    float d = fabsf(out.heartRate - dominantHrBpm);
    if (d > 24.0f) {
      float blend = isfinite(out.pulseRegularity) ? clampf(out.pulseRegularity, 0.25f, 0.80f) : 0.45f;
      out.heartRate = blend * out.heartRate + (1.0f - blend) * dominantHrBpm;
    }
  }
  if (!isfinite(out.beatPeriodSec) && isfinite(out.heartRate) && out.heartRate > PPG_EPS) {
    out.beatPeriodSec = 60.0f / out.heartRate;
  }
  if (!isfinite(out.systolicRiseSec) && isfinite(out.beatPeriodSec)) {
    out.systolicRiseSec = 0.30f * out.beatPeriodSec;
  }
  if (!isfinite(out.pulseRegularity)) out.pulseRegularity = 0.2f;
  Serial.printf("DEBUG HR beat=%.1f spec=%.1f reg=%.2f\n", beat.hrBpm, dominantHrBpm, out.pulseRegularity);

  out.entropyNorm = entropyNormalized(irNorm, nProc);
  out.spectralBandRatio = bandRatio;
  out.spectralHFtoBand = hfToBand;

  float rrCvSafe = isfinite(beat.rrCV) ? beat.rrCV : 0.20f;
  float ampCvSafe = isfinite(beat.ampCV) ? beat.ampCV : 0.20f;
  float widthCvSafe = isfinite(beat.pulseWidthCV) ? beat.pulseWidthCV : 0.20f;
  float notchSafe = isfinite(beat.dicroticPromMean) ? beat.dicroticPromMean : 0.30f;

  out.beatToBeatVar = 0.5f * (rrCvSafe + ampCvSafe);
  out.morphDistortion = clampf(
    0.5f * clampf(widthCvSafe / 0.30f, 0.0f, 1.0f) + 0.5f * (1.0f - clampf(notchSafe, 0.0f, 1.0f)),
    0.0f,
    1.0f
  );

  float absorptionComp = clampf((out.redIRRatio - 0.2f) / 1.8f, 0.0f, 1.0f);
  float beatVarComp = clampf(out.beatToBeatVar / 0.35f, 0.0f, 1.0f);
  float spectralComp = clampf(out.spectralBandRatio, 0.0f, 1.0f);
  float morphComp = clampf(out.morphDistortion, 0.0f, 1.0f);
  out.HOSI = 100.0f * (0.40f * absorptionComp + 0.20f * beatVarComp + 0.25f * spectralComp + 0.15f * morphComp);

  bool periodic_ok = isfinite(out.beatPeriodSec) && isfinite(out.systolicRiseSec) &&
                     (out.beatPeriodSec > 0.30f) && (out.beatPeriodSec < 1.8f) &&
                     (out.systolicRiseSec >= 0.04f * out.beatPeriodSec) &&
                     (out.systolicRiseSec <= 0.75f * out.beatPeriodSec);
  bool regular_ok = isfinite(out.pulseRegularity) && (out.pulseRegularity >= 0.08f);
  bool beat_support_ok = (out.beatsUsed >= 3) || (nPeaks >= 4) || isfinite(out.beatPeriodSec);
  bool amp_ok = isfinite(out.acdcIR) && (out.acdcIR > 0.00012f);
  out.valid = beat_support_ok &&
              isfinite(out.heartRate) &&
              (out.heartRate >= HR_MIN_BPM && out.heartRate <= HR_MAX_BPM) &&
              amp_ok &&
              periodic_ok &&
              regular_ok;
  return out;
}

void sendPPGPacket(const PPGFeatures &f) {
  auto finiteOr = [](float v, float fallback) -> float { return isfinite(v) ? v : fallback; };
  const uint32_t nowMs = millis();
  const float beatPeriod = finiteOr(f.beatPeriodSec, 0.0f);
  const float systolicRise = finiteOr(f.systolicRiseSec, 0.0f);
  const float regularity = finiteOr(f.pulseRegularity, 0.0f);

  char json[768];
  int n = snprintf(
    json,
    sizeof(json),
    "{\"device_ms\":%lu,\"last_systole_start_ms\":%lu,\"beat_period_sec\":%.4f,"
    "\"systolic_rise_sec\":%.4f,\"pulse_regularity\":%.4f,\"valid\":%d,\"features\":{"
    "\"hr_bpm\":%.3f,\"acdc_red\":%.6f,\"acdc_ir\":%.6f,\"red_ir_ratio\":%.6f,"
    "\"pulse_amp_var\":%.4f,\"pulse_width_ms\":%.3f,\"dicrotic_prom\":%.4f,"
    "\"entropy\":%.4f,\"beat_var\":%.4f,\"spectral_ratio\":%.4f,\"morph_dist\":%.4f,"
    "\"hosi\":%.3f}}",
    (unsigned long)nowMs,
    (unsigned long)f.lastSystoleStartMs,
    beatPeriod,
    systolicRise,
    regularity,
    (int)f.valid,
    finiteOr(f.heartRate, 0.0f),
    finiteOr(f.acdcRed, 0.0f),
    finiteOr(f.acdcIR, 0.0f),
    finiteOr(f.redIRRatio, 0.0f),
    finiteOr(f.pulseAmpVar, 0.0f),
    finiteOr(f.pulseWidthMs, 0.0f),
    finiteOr(f.dicroticProm, 0.0f),
    finiteOr(f.entropyNorm, 0.0f),
    finiteOr(f.beatToBeatVar, 0.0f),
    finiteOr(f.spectralBandRatio, 0.0f),
    finiteOr(f.morphDistortion, 0.0f),
    finiteOr(f.HOSI, 0.0f)
  );
  if (n <= 0 || n >= (int)sizeof(json)) {
    Serial.println("[WARN] JSON build failed/overflow.");
    return;
  }

  Serial.print("PPG_JSON,");
  Serial.println(json);
  particleSensor.clearFIFO();
}

void printFeatures(const PPGFeatures &f) {
  Serial.println("\n------ PPG RESULTS ------");
  Serial.println(f.valid ? "Signal Quality: GOOD" : "Signal Quality: LOW");
  Serial.printf("Heart Rate (BPM): %.2f\n", f.heartRate);
  Serial.printf("Beat Period (s): %.4f\n", f.beatPeriodSec);
  Serial.printf("Systolic Rise Time (s): %.4f\n", f.systolicRiseSec);
  Serial.printf("Pulse Regularity (0-1): %.4f\n", f.pulseRegularity);
  Serial.printf("HOSI (0-100): %.2f\n", f.HOSI);
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.printf("Reset reason: %d\n", (int)esp_reset_reason());
  Wire.begin(SDA_PIN, SCL_PIN);
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("MAX30102 not found");
    while (1) delay(100);
  }
  // Use averaging to suppress high-frequency noise and false peaks.
  particleSensor.setup(SENSOR_LED_AMPLITUDE, 4, 2, SAMPLE_RATE_HZ, 411, 16384);
  particleSensor.clearFIFO();
  setSensorLEDEnabled(true);
  Serial.println("MAX30102 ready. Serial PPG JSON stream enabled.");
}

void loop() {
  Serial.println("\nPlace finger steadily on sensor...");
  if (!waitForFinger(15000)) {
    Serial.println("Finger not stable, retry.");
    delay(1500);
    return;
  }

  uint32_t captureStartMs = millis();
  Serial.println("Capturing PPG...");
  bool ok = capturePPG(redRaw, irRaw, N_SAMPLES, 70000UL);
  if (!ok) {
    Serial.println("Capture timeout. Retry.");
    delay(1500);
    return;
  }

  PPGFeatures feat = computePPGFeatures(captureStartMs);
  printFeatures(feat);
  sendPPGPacket(feat);

  Serial.println("Capture done. Next packet in 3 sec...");
  delay(3000);
}
