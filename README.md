# STM32 Flight Controller with Sensor Fusion

Final-year project: a custom flight-controller baseboard for the **STM32 Nucleo-F446RE**,
with an MPU6050 IMU, a BMP280 barometer and a NEO-7M GPS + compass module.

The repository holds the PCB design files, the sensor-fusion analysis, and a Python
simulation of autonomous waypoint navigation.

## What is in this repository

| Folder | Contents |
|---|---|
| `hardware/kicad/` | KiCad 10 project: schematic, PCB layout, footprint library |
| `hardware/manufacturing/` | Gerber files (zip) and a 1:1 print of the board |
| `hardware/exports/` | Schematic PDF, PCB front and back SVG |
| `hardware/drc/` | Design-rule-check report (0 errors, 12 cosmetic warnings) |
| `simulation/` | Waypoint-navigation simulator, Monte-Carlo runs, results |
| `analysis/` | Script that turns logged sensor data into the result figures |
| `docs/figures/` | Result figures, schematic and PCB images, simulation figures |
| `docs/photos/` | Photos of the assembled board and the fabricated bare PCB |

## Hardware
![Assembled baseboard with Nucleo-F446RE, BMP280 and GPS module](docs/photos/assembled_baseboard_1.jpg)

*Assembled baseboard: Nucleo-F446RE plugged into the PCB, with the BMP280 and the GPS module on the right edge.*

![Assembled baseboard, second view](docs/photos/assembled_baseboard_2.jpg)

*Second view of the assembled baseboard.*

- 2-layer PCB, 120.1 mm x 128.1 mm, plugs onto the Nucleo morpho headers (CN7, CN10).
- Passive board: it only routes signals, 3.3 V, 5 V and ground to 15 connectors (J1 to J15).
- Sensors share the I2C1 bus (PB8 = SCL, PB9 = SDA). GPS uses USART1 (PA9 = TX, PA10 = RX).
- Four ESC signal connectors (J4 to J7): PA6, PA7, PB0, PB1.
- Spare ports: I2C3, USART3, USART6, CAN1, SPI2, 4 ADC inputs, 4 PWM, 5 GPIO.

## Sensor fusion

A complementary filter combines the MPU6050 gyroscope and accelerometer for roll and pitch
(tau = 0.5 s, 200 Hz). The BMP280 gives relative altitude; the GPS and compass give position
and heading.

Bench results (MPU6050 + BMP280):

- Roll noise at rest: 0.123 deg (accelerometer only) to 0.012 deg (fused).
- Pitch noise at rest: 0.137 deg to 0.032 deg.
- Barometer noise about 12.5 cm; measured 2.08 m lift against an estimated 2.5 m.

Figures are in `docs/figures/`. `analysis/analyze_fc_log.py` regenerates them from a logged CSV.

## Waypoint navigation simulation

Needs Python 3 and NumPy/Matplotlib (only for the figures).

```bash
cd simulation
python run_mc.py      # 7 cases x 10 random seeds, writes mc_results.json
python make_figs.py   # writes the figures and main_metrics.json
```

The simulated drone takes off to 15 m, flies to four waypoints (40,0), (40,40), (0,40), (0,0) m
and lands. Results with a NEO-7M-class GPS (10 runs): 10 of 10 completed, cross-track error
4.5 m RMS, landing error 3.6 m. With an ideal GPS the cross-track error drops to 1.1 m, so GPS
accuracy sets the waypoint accuracy. Airframe, GPS, compass and wind values are assumptions.

![simulated path](docs/figures/fig_sim_path.png)

## Status

- Baseboard designed, fabricated and assembled.
- Fusion algorithm tested on the bench with the MPU6050 and BMP280.
- Waypoint navigation checked in simulation.
- Next: STM32 I2C bring-up, replace the faulty GPS module, port the filter and controller to the STM32.
