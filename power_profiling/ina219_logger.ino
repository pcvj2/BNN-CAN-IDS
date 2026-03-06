/*
 * INA219 Power Logger for BNN IDS Benchmarking
 * ----------------------------------------------
 * Logs bus voltage (V), current (A), and power (W) from an INA219
 * sensor placed on the Raspberry Pi 4's 5V input rail.
 *
 * Output: CSV-formatted readings via Serial at 100ms intervals.
 * Control: Send 'p' to pause/resume logging, 'r' to reset sample count.
 *
 * Wiring (high-side measurement):
 *   INA219 VIN+  → 5V PSU output
 *   INA219 VIN-  → Raspberry Pi 5V pin
 *   INA219 VCC   → Arduino 5V
 *   INA219 GND   → Arduino GND (shared with Pi GND)
 *   INA219 SDA   → Arduino A4
 *   INA219 SCL   → Arduino A5
 */

#include <Wire.h>
#include <Adafruit_INA219.h>

Adafruit_INA219 ina219;

const unsigned long SAMPLE_INTERVAL_MS = 100;

unsigned long lastSampleTime = 0;
unsigned long sampleCount = 0;
unsigned long startTime = 0;
bool logging = true;

void setup() {
    Serial.begin(115200);
    while (!Serial) { ; }

    if (!ina219.begin()) {
        Serial.println("ERROR: INA219 not found. Check wiring.");
        while (1) { delay(10); }
    }

    // Default calibration: 32V, 2A range — sufficient for Pi 4 (~5V, <1A)
    ina219.setCalibration_32V_2A();

    startTime = millis();

    Serial.println("INA219 Power Logger — BNN IDS Benchmarking");
    Serial.println("Commands: 'p' = pause/resume, 'r' = reset counter");
    Serial.println("-------------------------------------------");
    Serial.println("sample,timestamp_ms,bus_voltage_V,current_mA,power_mW");
}

void loop() {
    // Handle serial commands
    if (Serial.available()) {
        char cmd = Serial.read();
        if (cmd == 'p' || cmd == 'P') {
            logging = !logging;
            Serial.print("# Logging ");
            Serial.println(logging ? "RESUMED" : "PAUSED");
        } else if (cmd == 'r' || cmd == 'R') {
            sampleCount = 0;
            startTime = millis();
            Serial.println("# Counter RESET");
        }
    }

    if (!logging) return;

    unsigned long now = millis();
    if (now - lastSampleTime >= SAMPLE_INTERVAL_MS) {
        lastSampleTime = now;

        float busVoltage_V  = ina219.getBusVoltage_V();
        float current_mA    = ina219.getCurrent_mA();
        float power_mW      = ina219.getPower_mW();

        unsigned long timestamp = now - startTime;

        sampleCount++;

        // CSV output: sample, timestamp_ms, voltage, current, power
        Serial.print(sampleCount);
        Serial.print(',');
        Serial.print(timestamp);
        Serial.print(',');
        Serial.print(busVoltage_V, 3);
        Serial.print(',');
        Serial.print(current_mA, 2);
        Serial.print(',');
        Serial.println(power_mW, 2);
    }
}
