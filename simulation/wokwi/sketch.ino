// Smart Vest - simulation Wokwi (ESP32) - v1
// Profil B : sport collectif a haute intensite (detection d'impact)
//
// Capteurs simules :
//   - DHT22      : temperature cutanee (GPIO 15)
//   - Potentio.  : rythme cardiaque, 40 a 200 bpm (GPIO 34)
//   - MPU6050    : acceleration, detection d'impact (I2C : SDA 21, SCL 22)
// Sortie : buzzer (GPIO 18) + messages JSON MQTT

#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

// ---------- Broches ----------
#define DHT_PIN     15
#define DHT_TYPE    DHT22
#define POT_PIN     34
#define BUZZER_PIN  18
#define SDA_PIN     21
#define SCL_PIN     22

// ---------- Seuils d'alerte ----------
const int   BPM_MAX         = 140;
const float TEMP_MAX        = 38.0;   // degres C
const float TEMP_MIN        = 35.0;   // degres C
const float SEUIL_IMPACT_G  = 3.0;    // simulation (valeur reelle visee : 8 a 10 g)

// ---------- Reseau / MQTT ----------
const char* WIFI_SSID   = "Wokwi-GUEST";
const char* WIFI_PASS   = "";
const char* MQTT_BROKER = "broker.hivemq.com";
const int   MQTT_PORT   = 1883;
// Broker public : garde un topic unique (ajoute un numero a toi)
const char* MQTT_TOPIC  = "smartvest/yesmine/data";

DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_MPU6050 mpu;
bool mpu_ok = false;
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

unsigned long dernierEnvoi = 0;
unsigned long dernierEssaiMqtt = 0;
const unsigned long PERIODE_MS = 500;

// Bip de ~100 ms a 2 kHz
void bip() {
  for (int i = 0; i < 200; i++) {
    digitalWrite(BUZZER_PIN, HIGH);
    delayMicroseconds(250);
    digitalWrite(BUZZER_PIN, LOW);
    delayMicroseconds(250);
  }
}

void connecterWifi() {
  Serial.print("Connexion Wi-Fi");
  WiFi.begin(WIFI_SSID, WIFI_PASS, 6);       // canal 6 pour Wokwi-GUEST
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
  }
  Serial.println(" OK");
}

void connecterMqtt() {
  if (mqtt.connected()) return;
  if (millis() - dernierEssaiMqtt < 2000) return;   // un essai toutes les 2 s
  dernierEssaiMqtt = millis();

  String id = "smartvest-yesmine-" + String(random(0xFFFFFF), HEX);
  Serial.print("Connexion MQTT... ");
  if (mqtt.connect(id.c_str())) {
    Serial.println("OK");
  } else {
    Serial.print("echec rc=");
    Serial.println(mqtt.state());
  }
}

void setup() {
  Serial.begin(115200);
  randomSeed(micros());
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  dht.begin();
  Wire.begin(SDA_PIN, SCL_PIN);
  mpu_ok = mpu.begin();
  if (mpu_ok) mpu.setAccelerometerRange(MPU6050_RANGE_16_G);
  else Serial.println("MPU6050 non detecte");

  connecterWifi();
  mqtt.setServer(MQTT_BROKER, MQTT_PORT);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) connecterWifi();
  connecterMqtt();
  mqtt.loop();

  if (millis() - dernierEnvoi < PERIODE_MS) return;
  dernierEnvoi = millis();

  // --- Rythme cardiaque simule par le potentiometre ---
  int bpm = map(analogRead(POT_PIN), 0, 4095, 40, 200);

  // --- Temperature ---
  float temp = dht.readTemperature();
  bool tempValide = !isnan(temp);

  // --- Acceleration (norme en g) ---
  float acc_g = 1.0;
  if (mpu_ok) {
    sensors_event_t a, g, t;
    mpu.getEvent(&a, &g, &t);
    acc_g = sqrt(a.acceleration.x * a.acceleration.x +
                 a.acceleration.y * a.acceleration.y +
                 a.acceleration.z * a.acceleration.z) / 9.81;
  }

  // --- Logique d'alerte ---
  bool alerteFC     = bpm > BPM_MAX;
  bool alerteTemp   = tempValide && (temp > TEMP_MAX || temp < TEMP_MIN);
  bool alerteImpact = acc_g > SEUIL_IMPACT_G;
  bool alerte       = alerteFC || alerteTemp || alerteImpact;

  if (alerte) bip();

  // --- Message JSON ---
  char msg[200];
  snprintf(msg, sizeof(msg),
    "{\"bpm\":%d,\"temp\":%.1f,\"acc_g\":%.2f,\"impact\":%d,\"alerte\":%d}",
    bpm, tempValide ? temp : 0.0, acc_g, alerteImpact, alerte);

  Serial.println(msg);
  if (mqtt.connected()) mqtt.publish(MQTT_TOPIC, msg);
}
