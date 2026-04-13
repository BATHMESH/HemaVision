#include <Wire.h>
#include "MAX30105.h"
#include <arduinoFFT.h>
#include <math.h>

MAX30105 particleSensor;

// ---------- Pins ----------
static constexpr int SDA_PIN = 21;
static constexpr int SCL_PIN = 22;

// ---------- Capture Config ----------
static constexpr uint16_t SAMPLE_RATE_HZ = 50;   // Use 50 first; if stable you can try 100
static constexpr uint16_t CAPTURE_SEC = 20;
static constexpr uint16_t N_SAMPLES = SAMPLE_RATE_HZ * CAPTURE_SEC;
static constexpr uint16_t FFT_SIZE = 1024;       // Closest power-of-2 for 1000 samples
static constexpr uint32_t IR_FINGER_THRESHOLD = 25000;  // Tune 15000-50000 per hardware
static constexpr float PPG_EPS = 1e-9f;
static constexpr int MAX_PEAKS = 120;

// Peak detection tuning
static constexpr float MIN_PEAK_DIST_SEC = 0.33f; // ~181 BPM upper limit
static constexpr float PEAK_THR_Z = 0.55f;

// ---------- Buffers ----------
static float redRaw[N_SAMPLES];
static float irRaw[N_SAMPLES];
static float redFilt[N_SAMPLES];
static float irFilt[N_SAMPLES];
static float irNorm[N_SAMPLES];

static double vReal[FFT_SIZE];
static double vImag[FFT_SIZE];
static int peakIdx[MAX_PEAKS];

struct BeatFeatures {
  float hrBpm = NAN;
  float ampCV = NAN;
  float rrCV = NAN;
  float pulseWidthMeanSec = NAN;
  float pulseWidthCV = NAN;
  float dicroticPromMean = NAN;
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

  float HOSI = NAN;  // 0..100
  int beatsUsed = 0;
  bool valid = false;
};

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

int detectPeaks(const float *x, int n, float thr, int minDist, int *out, int maxOut) {
  int count = 0;
  int last = -minDist;
  for (int i = 1; i < n - 1; i++) {
    bool isPeak = (x[i] > thr && x[i] > x[i - 1] && x[i] >= x[i + 1]);
    if (!isPeak) continue;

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
  int nRR = 0, nAmp = 0, nWidth = 0, nNotch = 0;

  for (int i = 1; i < pkCount; i++) {
    float rrSec = (pks[i] - pks[i - 1]) / (float)SAMPLE_RATE_HZ;
    if (rrSec > 0.25f && rrSec < 2.5f && nRR < MAX_PEAKS) rr[nRR++] = rrSec;
  }

  for (int k = 1; k < pkCount - 1; k++) {
    int prevP = pks[k - 1];
    int p = pks[k];
    int nextP = pks[k + 1];

    int troughL = findMinIndex(sig, prevP, p);
    int troughR = findMinIndex(sig, p, nextP);

    float A = sig[p] - sig[troughL];
    if (A <= PPG_EPS) continue;
    if (nAmp < MAX_PEAKS) amp[nAmp++] = A;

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

  float rrMean = meanf(rr, nRR);
  if (isfinite(rrMean) && rrMean > PPG_EPS) bf.hrBpm = 60.0f / rrMean;
  bf.rrCV = cvf(rr, nRR);
  bf.ampCV = cvf(amp, nAmp);
  bf.pulseWidthMeanSec = meanf(width, nWidth);
  bf.pulseWidthCV = cvf(width, nWidth);
  bf.dicroticPromMean = meanf(notchProm, nNotch);
  bf.beatsUsed = nAmp;
  return bf;
}

void spectralFeatures(const float *sig, int n, float &bandRatio, float &hfToBand) {
  for (int i = 0; i < FFT_SIZE; i++) {
    vReal[i] = (i < n) ? (double)sig[i] : 0.0;
    vImag[i] = 0.0;
  }

  ArduinoFFT<double> FFT = ArduinoFFT<double>(vReal, vImag, FFT_SIZE, (double)SAMPLE_RATE_HZ);
  FFT.windowing(FFT_WIN_TYP_HAMMING, FFT_FORWARD);
  FFT.compute(FFT_FORWARD);
  FFT.complexToMagnitude();

  const double df = (double)SAMPLE_RATE_HZ / FFT_SIZE;
  double total = 0.0, band = 0.0, hf = 0.0;
  for (int i = 1; i < FFT_SIZE / 2; i++) {
    double f = i * df;
    double p = vReal[i] * vReal[i];
    if (f >= 0.4 && f <= 8.0) total += p;
    if (f >= 0.7 && f <= 3.5) band += p;
    if (f >= 4.0 && f <= 8.0) hf += p;
  }

  bandRatio = (float)(band / (total + 1e-12));
  hfToBand = (float)(hf / (band + 1e-12));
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
        stableCount = 0;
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
      Serial.printf("Timeout: only %d/%d samples\n", idx, nSamples);
      return false;
    }
    delay(1);
  }
  return true;
}

PPGFeatures computePPGFeatures() {
  PPGFeatures out;

  float redDC = meanf(redRaw, N_SAMPLES);
  float irDC = meanf(irRaw, N_SAMPLES);

  preprocessPPG(redRaw, redFilt, N_SAMPLES);
  preprocessPPG(irRaw, irFilt, N_SAMPLES);

  float redAC = rmsf(redFilt, N_SAMPLES);
  float irAC = rmsf(irFilt, N_SAMPLES);

  out.acdcRed = redAC / (redDC + PPG_EPS);
  out.acdcIR = irAC / (irDC + PPG_EPS);
  out.redIRRatio = (redAC / (redDC + PPG_EPS)) / (irAC / (irDC + PPG_EPS));

  float irStd = stdf(irFilt, N_SAMPLES);
  if (!isfinite(irStd) || irStd < PPG_EPS) irStd = 1.0f;
  for (int i = 0; i < N_SAMPLES; i++) irNorm[i] = irFilt[i] / irStd;

  int minDist = (int)(MIN_PEAK_DIST_SEC * SAMPLE_RATE_HZ);
  int nPeaks = detectPeaks(irNorm, N_SAMPLES, PEAK_THR_Z, minDist, peakIdx, MAX_PEAKS);
  if (nPeaks < 5) nPeaks = detectPeaks(irNorm, N_SAMPLES, 0.40f, minDist, peakIdx, MAX_PEAKS);
  Serial.printf("DEBUG nPeaks=%d\n", nPeaks);

  BeatFeatures beat = extractBeatFeatures(irFilt, peakIdx, nPeaks);
  out.heartRate = beat.hrBpm;
  out.pulseAmpVar = beat.ampCV;
  out.dicroticProm = beat.dicroticPromMean;
  out.pulseWidthMs = beat.pulseWidthMeanSec * 1000.0f;
  out.beatsUsed = beat.beatsUsed;

  out.entropyNorm = entropyNormalized(irNorm, N_SAMPLES);

  float bandRatio, hfToBand;
  spectralFeatures(irFilt, N_SAMPLES, bandRatio, hfToBand);
  out.spectralBandRatio = bandRatio;
  out.spectralHFtoBand = hfToBand;

  float rrCvSafe = isfinite(beat.rrCV) ? beat.rrCV : 0.20f;
  float ampCvSafe = isfinite(beat.ampCV) ? beat.ampCV : 0.20f;
  float widthCvSafe = isfinite(beat.pulseWidthCV) ? beat.pulseWidthCV : 0.20f;
  float notchSafe = isfinite(beat.dicroticPromMean) ? beat.dicroticPromMean : 0.30f;

  out.beatToBeatVar = 0.5f * (rrCvSafe + ampCvSafe);
  out.morphDistortion = clampf(
    0.5f * clampf(widthCvSafe / 0.30f, 0.0f, 1.0f) +
    0.5f * (1.0f - clampf(notchSafe, 0.0f, 1.0f)),
    0.0f, 1.0f
  );

  float absorptionComp = clampf((out.redIRRatio - 0.2f) / 1.8f, 0.0f, 1.0f);
  float beatVarComp = clampf(out.beatToBeatVar / 0.35f, 0.0f, 1.0f);
  float spectralComp = clampf(out.spectralBandRatio, 0.0f, 1.0f);
  float morphComp = clampf(out.morphDistortion, 0.0f, 1.0f);

  out.HOSI = 100.0f * (
    0.40f * absorptionComp +
    0.20f * beatVarComp +
    0.25f * spectralComp +
    0.15f * morphComp
  );

  out.valid = (out.beatsUsed >= 6) &&
              isfinite(out.heartRate) &&
              (out.heartRate >= 40.0f && out.heartRate <= 200.0f) &&
              isfinite(out.acdcIR) &&
              (out.acdcIR > 0.0003f);
  return out;
}

void printFeatures(const PPGFeatures &f) {
  Serial.println("\n------ PPG RESULTS ------");
  Serial.println(f.valid ? "Signal Quality: GOOD" : "Signal Quality: LOW (reposition finger, reduce motion, retry)");
  Serial.printf("AC/DC Ratio (Red): %.6f\n", f.acdcRed);
  Serial.printf("AC/DC Ratio (IR): %.6f\n", f.acdcIR);
  Serial.printf("Red/IR Ratio: %.6f\n", f.redIRRatio);
  Serial.printf("Heart Rate (BPM): %.2f\n", f.heartRate);
  Serial.printf("Pulse Amplitude Variability (CV): %.4f\n", f.pulseAmpVar);
  Serial.printf("Pulse Width (ms): %.2f\n", f.pulseWidthMs);
  Serial.printf("Dicrotic Notch Prominence: %.4f\n", f.dicroticProm);
  Serial.printf("Waveform Entropy (0-1): %.4f\n", f.entropyNorm);
  Serial.printf("Beat-to-Beat Variance Index: %.4f\n", f.beatToBeatVar);
  Serial.printf("Spectral Band Ratio (0.7-3.5Hz / 0.4-8Hz): %.4f\n", f.spectralBandRatio);
  Serial.printf("Spectral HF-to-Band Ratio (4-8Hz / 0.7-3.5Hz): %.4f\n", f.spectralHFtoBand);
  Serial.printf("Pulse Morphology Distortion (0-1): %.4f\n", f.morphDistortion);
  Serial.printf("HOSI (0-100): %.2f\n", f.HOSI);
  Serial.printf("Beats Used: %d\n", f.beatsUsed);

  Serial.printf(
    "PPG_JSON,{\"hr_bpm\":%.2f,\"acdc_red\":%.6f,\"acdc_ir\":%.6f,\"red_ir_ratio\":%.6f,"
    "\"pulse_amp_var\":%.4f,\"pulse_width_ms\":%.2f,\"dicrotic_prom\":%.4f,\"entropy\":%.4f,"
    "\"beat_var\":%.4f,\"spectral_ratio\":%.4f,\"morph_dist\":%.4f,\"hosi\":%.2f,\"valid\":%d}\n",
    f.heartRate, f.acdcRed, f.acdcIR, f.redIRRatio, f.pulseAmpVar, f.pulseWidthMs,
    f.dicroticProm, f.entropyNorm, f.beatToBeatVar, f.spectralBandRatio, f.morphDistortion, f.HOSI, (int)f.valid
  );
}

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);

  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("MAX30102 not found. Check wiring.");
    while (1) delay(100);
  }

  particleSensor.setup(0x24, 1, 2, SAMPLE_RATE_HZ, 411, 16384);
  particleSensor.clearFIFO();
  particleSensor.setPulseAmplitudeRed(0x24);
  particleSensor.setPulseAmplitudeIR(0x24);
  particleSensor.setPulseAmplitudeGreen(0x00);

  Serial.println("MAX30102 ready.");
}

void loop() {
  Serial.println("\nPlace finger steadily on sensor...");
  if (!waitForFinger(15000)) {
    Serial.println("Finger not detected (stable). Retry.");
    delay(1500);
    return;
  }

  Serial.println("Capturing transmissive PPG for 20 sec...");
  bool ok = capturePPG(redRaw, irRaw, N_SAMPLES, 70000UL);
  if (!ok) {
    Serial.println("Capture timeout. Retry.");
    delay(1500);
    return;
  }

  PPGFeatures feat = computePPGFeatures();
  printFeatures(feat);

  Serial.println("Capture done. Remove finger. Next run in 4 sec...");
  delay(4000);
}
