# Results: local_nov08-17

Fit 800,000 rows / validation 487,830 / test 839,195 rows; disjoint split_groups (test = flights never seen in training or rule tuning).

Alarm rule per model: chosen on validation as the threshold + 'k of last m messages' that catches the most attacks with at most 1.0% of clean genuine flights alarming.

## Message level and alarm level

| model | features | n_features | precision | recall | f1 | fpr | roc_auc | alarm_rule | clean_flight_fa | attacks_caught | median_delay_s | val_clean_flight_fa | fit_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rf | all | 40 | 0.976 | 0.8305 | 0.8974 | 0.00712 | 0.9832 | 5 of 10 @ 0.6 | 0.0067 | 0.8874 | 35.2 | 0.0086 | 83.1 |
| gb | all | 40 | 0.9742 | 0.888 | 0.9291 | 0.00819 | 0.9888 | 5 of 10 @ 0.7 | 0.0077 | 0.9368 | 31.5 | 0.0082 | 34.1 |
| iso | all | 40 | 0.6114 | 0.0422 | 0.079 | 0.00936 | 0.6672 | 2 of 3 @ 0.491 | 0.0002 | 0.2642 | 5.7 | 0.0012 | 12.6 |
| rf | no_popup | 37 | 0.9643 | 0.7922 | 0.8698 | 0.01021 | 0.9752 | 4 of 8 @ 0.6 | 0.0113 | 0.878 | 33.7 | 0.0082 | 80.2 |
| gb | no_popup | 37 | 0.9571 | 0.856 | 0.9037 | 0.01336 | 0.9822 | 5 of 10 @ 0.7 | 0.0098 | 0.9234 | 34.9 | 0.009 | 20.8 |
| iso | no_popup | 37 | 0.5771 | 0.0361 | 0.068 | 0.00922 | 0.692 | 1 of 1 @ 0.49 | 0.0089 | 0.2678 | 0 | 0.0082 | 12.6 |
| rf | no_rssi | 34 | 0.9615 | 0.787 | 0.8655 | 0.01097 | 0.9657 | 4 of 8 @ 0.7 | 0.0077 | 0.7788 | 34.8 | 0.0078 | 63.3 |
| gb | no_rssi | 34 | 0.9548 | 0.8336 | 0.8901 | 0.01376 | 0.9723 | 3 of 6 @ 0.9 | 0.0038 | 0.8195 | 24.8 | 0.0071 | 19.2 |
| iso | no_rssi | 34 | 0.5837 | 0.038 | 0.0713 | 0.00944 | 0.6668 | 1 of 1 @ 0.498 | 0.0067 | 0.2654 | 0 | 0.0082 | 12.2 |
| rf | kin_only | 29 | 0.8844 | 0.6697 | 0.7622 | 0.03049 | 0.9197 | 1 of 1 @ 0.9 | 0.005 | 0.6667 | 21.6 | 0.0055 | 75.7 |
| gb | kin_only | 29 | 0.8757 | 0.7106 | 0.7846 | 0.03515 | 0.9262 | 1 of 1 @ 0.95 | 0.0091 | 0.6856 | 15 | 0.0067 | 18.9 |
| iso | kin_only | 29 | 0.5493 | 0.0324 | 0.0611 | 0.00925 | 0.6567 | 2 of 3 @ 0.51 | 0.0005 | 0.2634 | 5.7 | 0.0012 | 11.5 |

## Per attack type: rf, features=all

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.7322 | 0.9638 | 0.8211 |
| flood | 46921 | 42 | 0.9481 | 0.9977 | 1 |
| ghost | 41804 | 577 | 0.672 | 0.9697 | 0.8319 |
| icao_dup | 40921 | 668 | 0.8905 | 0.9953 | 0.9177 |
| position_offset | 44298 | 630 | 0.8953 | 0.9881 | 0.9635 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0071 |  | 0.0067 |

## Per attack type: gb, features=all

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.8344 | 0.9761 | 0.9171 |
| flood | 46921 | 42 | 0.9701 | 0.9986 | 1 |
| ghost | 41804 | 577 | 0.7683 | 0.9818 | 0.8977 |
| icao_dup | 40921 | 668 | 0.9293 | 0.9966 | 0.9431 |
| position_offset | 44298 | 630 | 0.928 | 0.9899 | 0.981 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0082 |  | 0.0077 |

## Per attack type: iso, features=all

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0 | 0.7045 | 0.0049 |
| flood | 46921 | 42 | 0 | 0.6188 | 0 |
| ghost | 41804 | 577 | 0 | 0.488 | 0 |
| icao_dup | 40921 | 668 | 0.2239 | 0.9656 | 0.997 |
| position_offset | 44298 | 630 | 0 | 0.5758 | 0 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0094 |  | 0.0002 |

## Per attack type: rf, features=no_popup

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.7558 | 0.9615 | 0.8472 |
| flood | 46921 | 42 | 0.8832 | 0.9924 | 1 |
| ghost | 41804 | 577 | 0.6089 | 0.9448 | 0.7886 |
| icao_dup | 40921 | 668 | 0.7955 | 0.9878 | 0.8847 |
| position_offset | 44298 | 630 | 0.9009 | 0.9871 | 0.9746 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0102 |  | 0.0113 |

## Per attack type: gb, features=no_popup

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.8426 | 0.9725 | 0.9203 |
| flood | 46921 | 42 | 0.9404 | 0.9958 | 1 |
| ghost | 41804 | 577 | 0.7116 | 0.9627 | 0.8648 |
| icao_dup | 40921 | 668 | 0.8362 | 0.9894 | 0.9147 |
| position_offset | 44298 | 630 | 0.934 | 0.989 | 0.9841 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0134 |  | 0.0098 |

## Per attack type: iso, features=no_popup

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0 | 0.7284 | 0.0049 |
| flood | 46921 | 42 | 0 | 0.6519 | 0.0476 |
| ghost | 41804 | 577 | 0 | 0.5017 | 0.0017 |
| icao_dup | 40921 | 668 | 0.1913 | 0.9625 | 1 |
| position_offset | 44298 | 630 | 0 | 0.6287 | 0.0063 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0092 |  | 0.0089 |

## Per attack type: rf, features=no_rssi

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.69 | 0.9255 | 0.7057 |
| flood | 46921 | 42 | 0.9215 | 0.9958 | 1 |
| ghost | 41804 | 577 | 0.5877 | 0.9338 | 0.6464 |
| icao_dup | 40921 | 668 | 0.8454 | 0.9897 | 0.8039 |
| position_offset | 44298 | 630 | 0.8724 | 0.9807 | 0.9302 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.011 |  | 0.0077 |

## Per attack type: gb, features=no_rssi

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.7707 | 0.9415 | 0.8033 |
| flood | 46921 | 42 | 0.9444 | 0.9967 | 1 |
| ghost | 41804 | 577 | 0.6511 | 0.9486 | 0.6586 |
| icao_dup | 40921 | 668 | 0.8844 | 0.9901 | 0.8293 |
| position_offset | 44298 | 630 | 0.9027 | 0.9821 | 0.9603 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0138 |  | 0.0038 |

## Per attack type: iso, features=no_rssi

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0 | 0.7235 | 0 |
| flood | 46921 | 42 | 0 | 0.5832 | 0.0238 |
| ghost | 41804 | 577 | 0 | 0.4518 | 0.0017 |
| icao_dup | 40921 | 668 | 0.2013 | 0.9625 | 1 |
| position_offset | 44298 | 630 | 0 | 0.6301 | 0.0032 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0094 |  | 0.0067 |

## Per attack type: rf, features=kin_only

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.7168 | 0.9166 | 0.6455 |
| flood | 46921 | 42 | 0.7627 | 0.9716 | 1 |
| ghost | 41804 | 577 | 0.4264 | 0.7661 | 0.3934 |
| icao_dup | 40921 | 668 | 0.5245 | 0.9565 | 0.6781 |
| position_offset | 44298 | 630 | 0.8893 | 0.9787 | 0.9032 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0305 |  | 0.005 |

## Per attack type: gb, features=kin_only

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0.7747 | 0.9273 | 0.8114 |
| flood | 46921 | 42 | 0.8356 | 0.9808 | 1 |
| ghost | 41804 | 577 | 0.465 | 0.783 | 0.4645 |
| icao_dup | 40921 | 668 | 0.5309 | 0.9524 | 0.4746 |
| position_offset | 44298 | 630 | 0.9142 | 0.9782 | 0.9683 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0351 |  | 0.0091 |

## Per attack type: iso, features=kin_only

| attack_type | messages | attacks | message_recall | roc_auc_vs_genuine | caught_by_alarm |
|---|---|---|---|---|---|
| alt_vel | 42910 | 615 | 0 | 0.7498 | 0 |
| flood | 46921 | 42 | 0 | 0.4724 | 0 |
| ghost | 41804 | 577 | 0 | 0.4563 | 0 |
| icao_dup | 40921 | 668 | 0.1716 | 0.9574 | 0.9985 |
| position_offset | 44298 | 630 | 0 | 0.673 | 0 |
| clean genuine flights (false alarm) | 622341 | 4168 | 0.0093 |  | 0.0005 |
