# DATASET_INSPECTION.md — Genuine NASA IMS Bearing Dataset Audit

**Project:** Workshop Machine Failure Forecaster (`ML-10 | Cybernaut`)  
**Inspection Mode:** Strict read-only inspection of actual extracted files (zero modification to raw archive).

## 1. Archive Provenance

- **Original User File:** `D:\IMS.zip` (copied read-only to `data/raw/IMS.zip`)
- **Archive Size:** `1,061,902,801` bytes (~1.01 GB)
- **SHA-256 Hash:** `6CB42C263B0281C725ABF99F4B9FCF49915C949F31DBD2333877DC2E06CE9EC2`
- **Archive Contents:**
  - `IMS/1st_test.rar` (`366,567,310` bytes)
  - `IMS/2nd_test.rar` (`85,581,092` bytes)
  - `IMS/3rd_test.rar` (`609,047,134` bytes)
  - `IMS/Readme Document for IMS Bearing Data.pdf` (`400,443` bytes)
  - Ignored macOS metadata entries under `__MACOSX/`

## 2. Verified Extracted Experiment Structure

| Experiment | Actual Folder | Files Found | Valid Files | Invalid / Corrupt | Near-Zero Shutdown | Channels | Format | Start Timestamp | End Timestamp | Calendar Span (h) | Median Interval | Gaps > 30 min | Max Gap (h) |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **`1st_test`** | `1st_test` | 2,156 | 2,156 | 0 | 0 | 8 | Tab-delimited ASCII | `2003-10-22 12:06:24` | `2003-11-25 23:39:56` | 827.559 | 10.0 min | 24 | 148.426 |
| **`2nd_test`** | `2nd_test` | 984 | 984 | 0 | 2 | 4 | Tab-delimited ASCII | `2004-02-12 10:32:39` | `2004-02-19 06:22:39` | 163.833 | 10.0 min | 0 | 0.167 |
| **`3rd_test`** | `4th_test/txt` | 6,324 | 6,324 | 0 | 1 | 4 | Tab-delimited ASCII | `2004-03-04 09:27:46` | `2004-04-18 02:42:55` | 1,073.253 | 10.0 min | 4 | 7.532 |
| **TOTAL** | — | **9,464** | **9,464** | **0** | **3** | — | ASCII (20,480 pts/file) | — | — | — | — | **28** | — |

## 3. Sampling & Signal Characteristics

- **Samples per File:** Every single one of the `9,464` files contains exactly **20,480 rows** (zero short/corrupt files, zero `NaN`/`Inf` values).
- **Sampling Rate (Readme):** `20,000 Hz` (note: `20,480 / 20,000 = 1.024 seconds` exact duration, although the NASA Readme loosely refers to "1-second snapshots").
- **Sensor Hardware (Constant Spec):** PCB 353B33 Quartz ICP accelerometers, NI DAQ Card 6062E, Rexnord ZA-2115 double-row bearings, 2000 RPM constant AC motor, 6000 lbs constant spring radial load, force lubricated.
- **Invalid Timestamps / Duplicates / Out-of-Order Files:** `0` invalid, `0` duplicate, `0` out-of-order across all three experiments.
- **Channel Mapping:**
  - `1st_test` (8 ch, x/y axes per bearing): `B1 (ch 1,2)`, `B2 (ch 3,4)`, `B3 (ch 5,6)`, `B4 (ch 7,8)`
  - `2nd_test` & `3rd_test` (4 ch, 1 axis per bearing): `B1 (ch 1)`, `B2 (ch 2)`, `B3 (ch 3)`, `B4 (ch 4)`

## 4. Critical Real-World Data Discoveries

1. **Major Discrepancy vs. NASA Readme (Set No. 3):**
   - The official NASA Readme states *"4,448 files, March 4, 2004 09:27:46 to April 4, 2004 19:01:57."*
   - The **actual** `3rd_test.rar` extracts to folder **`4th_test/txt`** containing **6,324 files** ending **`2004-04-18 02:42:55`** (`4,477` files through April 4, plus `1,847` additional files leading to the actual outer-race failure spike on Bearing 3!).
2. **End-of-Run Near-Zero Shutdown Recordings (3 files):**
   - `2nd_test`: `2004.02.19.06.12.39` and `2004.02.19.06.22.39` (max channel RMS ≈ 0.002–0.004 g immediately after Bearing 1 hit the ±5.0 sensor saturation rail).
   - `3rd_test`: `2004.04.18.02.42.55` (max channel RMS ≈ 0.004 g immediately after Bearing 3 reached RMS = 0.759 g / ±5.0 peak).
   - These 3 files are preserved untouched in raw data, flagged `is_shutdown_like = True` in `recording_manifest.csv` and `validation_report.json`, and excluded from pre-failure modeling labels so shutdown silence does not distort failure-endpoint timing.
3. **Significant Downtime / Resumption Gaps:**
   - `1st_test` contains **24 recording gaps > 30 minutes** (longest: **148.426 hours**, Oct 23 → Oct 29, 2003). Per NASA Readme, gaps represent experiment pauses/resumptions on subsequent working days.
   - `2nd_test` is completely continuous (`0` gaps > 30 min).
   - `3rd_test` contains **4 recording gaps > 30 minutes** (longest: **7.532 hours**).
4. **Documented Failure Endpoints (NASA Readme):**
   - `1st_test`: Inner race defect in Bearing 3 (`ch_5`, `ch_6`) and roller element defect in Bearing 4 (`ch_7`, `ch_8`).
   - `2nd_test`: Outer race failure in Bearing 1 (`ch_1`).
   - `3rd_test`: Outer race failure in Bearing 3 (`ch_3`).

## 5. Unavailable Metadata (Never Fabricated)

The NASA IMS Bearing Dataset does **not** include:
- Per-timestamp temperature measurements
- Time-varying machine load measurements
- True operating-hours meter counters
- Maintenance/replacement reset event logs
- Exact fault-initiation timestamps (only post-test failure modes)
