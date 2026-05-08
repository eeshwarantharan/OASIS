// ─────────────────────────────────────────────────────────────────────────────
//  ESP32-CAM (AI-Thinker)  |  JPEG UDP streamer with NTP sync
// ─────────────────────────────────────────────────────────────────────────────

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiUdp.h>
#include "time.h"
#include <sys/time.h>
#include "soc/soc.h"           // Disable brownout problems
#include "soc/rtc_cntl_reg.h"  // Disable brownout problems

// ── Config — edit these ───────────────────────────────────────────────────────
const char* WIFI_SSID      = "YOUR_SSID";
const char* WIFI_PASS      = "YOUR_PASS";
const char* PC_IP          = "YOUR_LAPTOP_IP";
const int    UDP_PORT    = 5006;              // different port from IMU (5005)
const char* NTP_SERVER  = "pool.ntp.org";
const int    TARGET_FPS  = 15;
const int    FRAME_US    = 1000000 / TARGET_FPS;

// ── NTP re-sync ───────────────────────────────────────────────────────────────
const unsigned long NTP_RESYNC_MS = 30000;

// ── AI-THINKER ESP32-CAM PIN MAP ──────────────────────────────────────────────
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ── UDP chunk size ────────────────────────────────────────────────────────────
#define HEADER_SIZE   20
#define CHUNK_DATA    1440                     // keeps total UDP payload ≤ 1460
#define PKT_BUF_SIZE  (HEADER_SIZE + CHUNK_DATA)

// ── Globals ───────────────────────────────────────────────────────────────────
WiFiUDP         udp;
uint32_t        frameId      = 0;
unsigned long   lastNtpSync  = 0;
int64_t         ntpBaseUs    = 0;
unsigned long   localBaseMs  = 0;
uint8_t         pktBuf[PKT_BUF_SIZE];

// ── Helpers ───────────────────────────────────────────────────────────────────
void writeU16(uint8_t* b, int o, uint16_t v) {
  b[o]   =  v & 0xFF;
  b[o+1] = (v >> 8) & 0xFF;
}
void writeU32(uint8_t* b, int o, uint32_t v) {
  b[o]   =  v & 0xFF;
  b[o+1] = (v >>  8) & 0xFF;
  b[o+2] = (v >> 16) & 0xFF;
  b[o+3] = (v >> 24) & 0xFF;
}
void writeI64(uint8_t* b, int o, int64_t v) {
  for (int i = 0; i < 8; i++) b[o+i] = (v >> (8*i)) & 0xFF;
}

int64_t nowUs() {
  return ntpBaseUs + (int64_t)(millis() - localBaseMs) * 1000LL;
}

// ── NTP sync ──────────────────────────────────────────────────────────────────
void syncNTP() {
  Serial.print("[NTP] Syncing...");
  configTime(0, 0, NTP_SERVER);
  struct tm ti;
  int r = 0;
  while (!getLocalTime(&ti) && r++ < 20) delay(500);
  if (r >= 20) { Serial.println(" FAILED"); return; }
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  ntpBaseUs   = (int64_t)tv.tv_sec * 1000000LL + tv.tv_usec;
  localBaseMs = millis();
  lastNtpSync = millis();
  Serial.printf(" OK — epoch %lld us\n", ntpBaseUs);
}

// ── Camera init ───────────────────────────────────────────────────────────────
bool initCamera() {
  camera_config_t cfg;
  cfg.ledc_channel = LEDC_CHANNEL_0;
  cfg.ledc_timer   = LEDC_TIMER_0;
  cfg.pin_d0       = Y2_GPIO_NUM;
  cfg.pin_d1       = Y3_GPIO_NUM;
  cfg.pin_d2       = Y4_GPIO_NUM;
  cfg.pin_d3       = Y5_GPIO_NUM;
  cfg.pin_d4       = Y6_GPIO_NUM;
  cfg.pin_d5       = Y7_GPIO_NUM;
  cfg.pin_d6       = Y8_GPIO_NUM;
  cfg.pin_d7       = Y9_GPIO_NUM;
  cfg.pin_xclk     = XCLK_GPIO_NUM;
  cfg.pin_pclk     = PCLK_GPIO_NUM;
  cfg.pin_vsync    = VSYNC_GPIO_NUM;
  cfg.pin_href     = HREF_GPIO_NUM;
  cfg.pin_sscb_sda = SIOD_GPIO_NUM;
  cfg.pin_sscb_scl = SIOC_GPIO_NUM;
  cfg.pin_pwdn     = PWDN_GPIO_NUM;
  cfg.pin_reset    = RESET_GPIO_NUM;
  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_JPEG;

  // Initialize with PSRAM checks
  if (psramFound()) {
    Serial.println("[CAM] PSRAM found! Using high-performance buffers.");
    cfg.frame_size   = FRAMESIZE_QVGA; // 320x240
    cfg.jpeg_quality = 12;             // Lower number = higher quality
    cfg.fb_count     = 2;              // Double buffering
  } else {
    Serial.println("[CAM] WARNING: No PSRAM. Falling back to safe mode.");
    cfg.frame_size   = FRAMESIZE_QVGA; // 320x240
    cfg.jpeg_quality = 15;
    cfg.fb_count     = 1;
  }

  esp_err_t err = esp_camera_init(&cfg);
  if (err != ESP_OK) {
    Serial.printf("[CAM] Init failed: 0x%x\n", err);
    return false;
  }

  // Tune sensor for indoor hand-detection use
  sensor_t* s = esp_camera_sensor_get();
  s->set_brightness(s, 1);
  s->set_contrast(s, 1);
  s->set_saturation(s, 0);
  s->set_whitebal(s, 1);
  s->set_awb_gain(s, 1);
  s->set_exposure_ctrl(s, 1);
  s->set_aec2(s, 1);        // advanced auto-exposure

  Serial.println("[CAM] Ready — QVGA JPEG");
  return true;
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
  // Disable brownout detector to prevent reboot loop during WiFi spike
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); 
  
  Serial.begin(115200);
  delay(1000);

  Serial.println("======================================");
  Serial.println("  CAM UDP Streamer — ESP32-CAM AI-THINKER");
  Serial.println("======================================");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("[Wi-Fi] Connecting");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.printf("\n[Wi-Fi] IP: %s\n", WiFi.localIP().toString().c_str());

  syncNTP();
  udp.begin(UDP_PORT);
  Serial.printf("[UDP] Streaming to %s:%d\n", PC_IP, UDP_PORT);

  if (!initCamera()) {
    Serial.println("[CAM] Fatal — halting");
    while (true) delay(1000);
  }

  Serial.printf("[CAM] Streaming at %d fps target\n\n", TARGET_FPS);
}

// ── Loop ──────────────────────────────────────────────────────────────────────
void loop() {
  unsigned long t0 = micros();

  if (millis() - lastNtpSync > NTP_RESYNC_MS) syncNTP();

  // Capture frame
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("[CAM] Frame capture failed");
    delay(100);
    return;
  }

  // Timestamp at capture (before transmission delay)
  int64_t ts = nowUs();

  size_t  total      = fb->len;
  uint16_t totalChunks = (total + CHUNK_DATA - 1) / CHUNK_DATA;

  // Send frame as chunks
  for (uint16_t ci = 0; ci < totalChunks; ci++) {
    size_t   offset    = ci * CHUNK_DATA;
    uint16_t chunkSize = (uint16_t)min((size_t)CHUNK_DATA, total - offset);

    // Build header
    writeU32(pktBuf,  0, frameId);
    writeI64(pktBuf,  4, ts);
    writeU16(pktBuf, 12, ci);
    writeU16(pktBuf, 14, totalChunks);
    writeU16(pktBuf, 16, chunkSize);
    writeU16(pktBuf, 18, 0);  // reserved

    // Copy JPEG chunk
    memcpy(pktBuf + HEADER_SIZE, fb->buf + offset, chunkSize);

    udp.beginPacket(PC_IP, UDP_PORT);
    udp.write(pktBuf, HEADER_SIZE + chunkSize);
    udp.endPacket();
  }

  esp_camera_fb_return(fb);

  // Log every 30 frames (~2 s)
  if (frameId % 30 == 0) {
    Serial.printf("frame=%u  ts=%lld  size=%u B  chunks=%u\n",
      frameId, ts, (unsigned)total, totalChunks);
  }

  frameId++;

  // Pace to TARGET_FPS
  long elapsed   = (long)(micros() - t0);
  long remaining = FRAME_US - elapsed;
  if (remaining > 0) delayMicroseconds(remaining);
}