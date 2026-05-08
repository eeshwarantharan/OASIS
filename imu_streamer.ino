// ─────────────────────────────────────────────────────────────────────────────
//  ESP32-C3  |  MPU6050 IMU  |  UDP streamer with NTP sync
//  Packet: seq(4) + timestamp_us(8) + ax(4) + ay(4) + az(4) + gx(4) + gy(4) + gz(4)
//  Total : 36 bytes per packet
// ─────────────────────────────────────────────────────────────────────────────

#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ── Config — edit these ───────────────────────────────────────────────────────
const char* WIFI_SSID    = "YOUR_SSID";
const char* WIFI_PASS    = "YOUR_PASS";
const char* PC_IP        = "YOUR_LAPTOP_IP";   // IP of your PC / receiver
const int    UDP_PORT    = 5005;               // must match receiver
const char*  NTP_SERVER  = "pool.ntp.org";
const long   GMT_OFFSET  = 0;                  // UTC — keep 0 for sync math
const int    DST_OFFSET  = 0;

// ── IMU sample rate ───────────────────────────────────────────────────────────
const int    SAMPLE_HZ   = 100;                // 100 Hz
const int    SAMPLE_US   = 1000000 / SAMPLE_HZ;

// ── NTP re-sync interval ──────────────────────────────────────────────────────
const unsigned long NTP_RESYNC_MS = 30000;     // re-sync every 30 s

// ── Pin config ────────────────────────────────────────────────────────────────
#define SDA_PIN 4
#define SCL_PIN 5

// ── Packet structure (36 bytes, packed) ───────────────────────────────────────
// Using a plain byte buffer so it's endian-transparent on the wire.
// Receiver must unpack in the same order.
//
//  Offset  Type     Field
//  0       uint32   seq          — packet sequence number (rolls over at 2^32)
//  4       int64    timestamp_us — microseconds since Unix epoch (from NTP)
//  12      float    accel_x      — m/s²
//  16      float    accel_y
//  20      float    accel_z
//  24      float    gyro_x       — rad/s
//  28      float    gyro_y
//  32      float    gyro_z
//  ──────────────────────────────
//  36 bytes total

#define PKT_SIZE 36

// ── Globals ───────────────────────────────────────────────────────────────────
Adafruit_MPU6050 mpu;
WiFiUDP          udp;

uint32_t         seq           = 0;
unsigned long    lastNtpSync   = 0;
int64_t          ntpBaseUs     = 0;   // Unix epoch us at the moment of NTP sync
unsigned long    localBaseMs   = 0;   // millis() at the moment of NTP sync

uint8_t          pkt[PKT_SIZE];

// ── Helpers ───────────────────────────────────────────────────────────────────

// Write a uint32 little-endian into buf at offset
void writeU32(uint8_t* buf, int offset, uint32_t v) {
  buf[offset+0] = v & 0xFF;
  buf[offset+1] = (v >> 8) & 0xFF;
  buf[offset+2] = (v >> 16) & 0xFF;
  buf[offset+3] = (v >> 24) & 0xFF;
}

// Write an int64 little-endian into buf at offset
void writeI64(uint8_t* buf, int offset, int64_t v) {
  for (int i = 0; i < 8; i++) {
    buf[offset+i] = (v >> (8*i)) & 0xFF;
  }
}

// Write a float little-endian into buf at offset
void writeF32(uint8_t* buf, int offset, float v) {
  uint32_t tmp;
  memcpy(&tmp, &v, 4);
  writeU32(buf, offset, tmp);
}

// Returns microseconds since Unix epoch, using NTP base + elapsed millis()
// Avoids calling gettimeofday() every sample (slow on ESP32)
int64_t nowUs() {
  unsigned long elapsed = millis() - localBaseMs;
  return ntpBaseUs + (int64_t)elapsed * 1000LL;
}

// ── NTP sync ──────────────────────────────────────────────────────────────────
void syncNTP() {
  Serial.print("[NTP] Syncing...");
  configTime(GMT_OFFSET, DST_OFFSET, NTP_SERVER);

  struct tm ti;
  int retries = 0;
  while (!getLocalTime(&ti) && retries < 20) {
    delay(500);
    retries++;
  }

  if (retries >= 20) {
    Serial.println(" FAILED (using last known time)");
    return;
  }

  // Capture Unix epoch in microseconds
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  ntpBaseUs  = (int64_t)tv.tv_sec * 1000000LL + tv.tv_usec;
  localBaseMs = millis();
  lastNtpSync = millis();

  Serial.printf(" OK — epoch %lld us\n", ntpBaseUs);
}

// ── Wi-Fi connect ─────────────────────────────────────────────────────────────
void connectWiFi() {
  Serial.printf("[Wi-Fi] Connecting to %s", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.printf("\n[Wi-Fi] Connected — IP: %s\n", WiFi.localIP().toString().c_str());
}

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("================================");
  Serial.println("  IMU UDP Streamer — ESP32-C3");
  Serial.println("================================");

  // ── Wi-Fi ──────────────────────────────────────────────────────────────────
  connectWiFi();

  // ── NTP ────────────────────────────────────────────────────────────────────
  syncNTP();

  // ── UDP ────────────────────────────────────────────────────────────────────
  udp.begin(UDP_PORT);
  Serial.printf("[UDP] Streaming to %s:%d\n", PC_IP, UDP_PORT);

  // ── MPU6050 ────────────────────────────────────────────────────────────────
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  Serial.println("[MPU] Initialising...");
  if (!mpu.begin(0x68) && !mpu.begin(0x69)) {
    Serial.println("[MPU] ERROR: not found — halting");
    // Safe halt — feed watchdog, don't reboot loop
    while (true) { delay(1000); }
  }

  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_44_HZ);  // 44 Hz LPF suits 100 Hz sampling
  Serial.println("[MPU] Ready");

  Serial.printf("[IMU] Streaming at %d Hz\n\n", SAMPLE_HZ);
}

// ── Loop ──────────────────────────────────────────────────────────────────────
void loop() {
  unsigned long loopStart = micros();

  // ── Periodic NTP re-sync ───────────────────────────────────────────────────
  if (millis() - lastNtpSync > NTP_RESYNC_MS) {
    syncNTP();  // takes ~200ms — acceptable gap in the stream for gesture use
  }

  // ── Read IMU ───────────────────────────────────────────────────────────────
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  int64_t ts = nowUs();  // timestamp right after read

  // ── Build packet ───────────────────────────────────────────────────────────
  writeU32(pkt,  0, seq++);
  writeI64(pkt,  4, ts);
  writeF32(pkt, 12, a.acceleration.x);
  writeF32(pkt, 16, a.acceleration.y);
  writeF32(pkt, 20, a.acceleration.z);
  writeF32(pkt, 24, g.gyro.x);
  writeF32(pkt, 28, g.gyro.y);
  writeF32(pkt, 32, g.gyro.z);

  // ── Send UDP ───────────────────────────────────────────────────────────────
  udp.beginPacket(PC_IP, UDP_PORT);
  udp.write(pkt, PKT_SIZE);
  udp.endPacket();

  // ── Debug print every 50 packets (every 0.5 s) ────────────────────────────
  if (seq % 50 == 0) {
    Serial.printf("seq=%u  ts=%lld  ax=%.3f ay=%.3f az=%.3f  gx=%.3f gy=%.3f gz=%.3f\n",
      seq, ts,
      a.acceleration.x, a.acceleration.y, a.acceleration.z,
      g.gyro.x, g.gyro.y, g.gyro.z);
  }

  // ── Pace to SAMPLE_HZ ─────────────────────────────────────────────────────
  long elapsed = (long)(micros() - loopStart);
  long remaining = SAMPLE_US - elapsed;
  if (remaining > 0) delayMicroseconds(remaining);
}