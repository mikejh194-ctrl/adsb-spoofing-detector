# Cross-source evaluation: local_nov08-17 -> opensky_20261105

Gradient boosting, no signal-strength features. 'own receiver' rows: trained and alarm rule tuned on the own-receiver fit/validation split, reported on its test split. 'OpenSky (cross-source)': the same model and rule applied unchanged to all OpenSky rows. 'rule re-tuned on clean OpenSky traffic': the own-receiver model, with only its alarm rule re-chosen so that at most --max-fa of clean OpenSky validation flights alarm (no OpenSky attack labels used), reported on the OpenSky test split. 'trained on OpenSky': separate model, split and rule on the OpenSky data alone.

| features | trained_on | tested_on | alarm_rule | attacks_caught | clean_flight_fa | median_delay_s | f1 | precision | recall | roc_auc | attacks | clean_flights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_rssi | own receiver | own receiver (test) | 3 of 6 @ 0.9 | 0.8195 | 0.0038 | 24.8 | 0.8901 | 0.9548 | 0.8336 | 0.9723 | 2532 | 4168 |
| no_rssi | own receiver | OpenSky (cross-source) | 3 of 6 @ 0.9 | 0.879 | 0.5898 | 14.9 | 0.6135 | 0.4781 | 0.8559 | 0.855 | 3522 | 2338 |
| no_rssi | OpenSky | OpenSky (test) | 2 of 4 @ 0.95 | 0.7425 | 0.0142 | 20 | 0.8801 | 0.9327 | 0.8331 | 0.9725 | 905 | 564 |
| no_rssi_popup | own receiver | own receiver (test) | 1 of 1 @ 0.95 | 0.7611 | 0.0101 | 12.5 | 0.822 | 0.9143 | 0.7466 | 0.9423 | 2532 | 4168 |
| no_rssi_popup | own receiver | OpenSky (cross-source) | 1 of 1 @ 0.95 | 0.6988 | 0.1651 | 15.2 | 0.7299 | 0.7812 | 0.6849 | 0.8804 | 3522 | 2338 |
| no_rssi_popup | own receiver | OpenSky (test), rule re-tuned on clean OpenSky traffic | 4 of 8 @ 0.99 | 0.442 | 0.0018 | 45.6 | 0.729 | 0.7813 | 0.6833 | 0.879 | 905 | 564 |
| no_rssi_popup | OpenSky | OpenSky (test) | 4 of 8 @ 0.9 | 0.6387 | 0.0089 | 34.5 | 0.7916 | 0.8749 | 0.7228 | 0.9287 | 905 | 564 |
| kin_only | own receiver | own receiver (test) | 1 of 1 @ 0.95 | 0.6856 | 0.0091 | 15 | 0.7846 | 0.8757 | 0.7106 | 0.9262 | 2532 | 4168 |
| kin_only | own receiver | OpenSky (cross-source) | 1 of 1 @ 0.95 | 0.6834 | 0.1591 | 16.6 | 0.7316 | 0.7564 | 0.7085 | 0.894 | 3522 | 2338 |
| kin_only | own receiver | OpenSky (test), rule re-tuned on clean OpenSky traffic | 3 of 6 @ 0.99 | 0.442 | 0.0053 | 40.1 | 0.7352 | 0.7556 | 0.7159 | 0.8953 | 905 | 564 |
| kin_only | OpenSky | OpenSky (test) | 2 of 4 @ 0.95 | 0.5978 | 0.0089 | 25.1 | 0.7866 | 0.8585 | 0.7257 | 0.9243 | 905 | 564 |
| kin_no_timing | own receiver | own receiver (test) | 4 of 8 @ 0.8 | 0.6244 | 0.0094 | 37.1 | 0.7783 | 0.8725 | 0.7024 | 0.9236 | 2532 | 4168 |
| kin_no_timing | own receiver | OpenSky (cross-source) | 4 of 8 @ 0.8 | 0.6968 | 0.0817 | 34.8 | 0.73 | 0.778 | 0.6875 | 0.8918 | 3522 | 2338 |
| kin_no_timing | own receiver | OpenSky (test), rule re-tuned on clean OpenSky traffic | 4 of 8 @ 0.97 | 0.5083 | 0.0071 | 44.8 | 0.7336 | 0.7753 | 0.6962 | 0.8937 | 905 | 564 |
| kin_no_timing | OpenSky | OpenSky (test) | 2 of 4 @ 0.95 | 0.5956 | 0.0071 | 25.4 | 0.781 | 0.8553 | 0.7185 | 0.9228 | 905 | 564 |

## Attacks caught by type

| features | trained_on | tested_on | flood | position_offset | icao_dup | alt_vel | ghost |
|---|---|---|---|---|---|---|---|
| no_rssi | own receiver | own receiver (test) | 1 | 0.9603 | 0.8293 | 0.8033 | 0.6586 |
| no_rssi | own receiver | OpenSky (cross-source) | 1 | 0.9857 | 0.8584 | 0.8654 | 0.82 |
| no_rssi | OpenSky | OpenSky (test) | 1 | 0.9634 | 0.491 | 0.6961 | 0.8097 |
| no_rssi_popup | own receiver | own receiver (test) | 1 | 0.9746 | 0.7545 | 0.8081 | 0.4679 |
| no_rssi_popup | own receiver | OpenSky (cross-source) | 1 | 0.9883 | 0.4547 | 0.8222 | 0.5664 |
| no_rssi_popup | own receiver | OpenSky (test), rule re-tuned on clean OpenSky traffic | 1 | 0.9005 | 0.0315 | 0.7108 | 0.209 |
| no_rssi_popup | OpenSky | OpenSky (test) | 1 | 0.9686 | 0.2523 | 0.75 | 0.6119 |
| kin_only | own receiver | own receiver (test) | 1 | 0.9683 | 0.4746 | 0.8114 | 0.4645 |
| kin_only | own receiver | OpenSky (cross-source) | 1 | 0.9857 | 0.3876 | 0.8222 | 0.5682 |
| kin_only | own receiver | OpenSky (test), rule re-tuned on clean OpenSky traffic | 1 | 0.911 | 0.0045 | 0.7108 | 0.2239 |
| kin_only | OpenSky | OpenSky (test) | 1 | 0.9686 | 0.1081 | 0.7353 | 0.6045 |
| kin_no_timing | own receiver | own receiver (test) | 1 | 0.9667 | 0.2275 | 0.813 | 0.4818 |
| kin_no_timing | own receiver | OpenSky (cross-source) | 1 | 0.9791 | 0.4671 | 0.8157 | 0.5618 |
| kin_no_timing | own receiver | OpenSky (test), rule re-tuned on clean OpenSky traffic | 1 | 0.9162 | 0.0811 | 0.7304 | 0.3657 |
| kin_no_timing | OpenSky | OpenSky (test) | 1 | 0.9581 | 0.1351 | 0.7451 | 0.5746 |
