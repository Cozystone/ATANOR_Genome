
### stable - 256 lives per row

| script | survived | body gained / life | good | bad | timeout | cut short | rounds | checks | checks when already known |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle (truth) | 256/256 | 13.48 | 11503 | 0 | 0 | 256 | 11759 | 0 | 0/5675 |
| check after dark | 256/256 | 9.42 | 8044 | 0 | 0 | 256 | 8300 | 4207 | 0/4003 |
| never check, follow last meal | 256/256 | 13.23 | 11371 | 128 | 0 | 256 | 11755 | 0 | 0/5671 |
| check every round | 256/256 | 7.33 | 6257 | 0 | 0 | 256 | 6513 | 6375 | 3034/3109 |
| check every round, ignore it | 2/256 | 0.26 | 554 | 540 | 0 | 256 | 1350 | 1184 | 478/555 |
| random fruit | 2/256 | 0.45 | 1111 | 1089 | 0 | 256 | 2456 | 0 | 0/1109 |
| nearest fruit | 1/256 | 0.50 | 1263 | 1258 | 0 | 256 | 2777 | 0 | 0/1248 |
| random torque | 0/256 | 0.03 | 46 | 37 | 472 | 256 | 811 | 33 | 4/76 |
| no movement | 0/256 | 0.00 | 0 | 0 | 512 | 256 | 768 | 0 | 0/0 |
| check after dark (senses only) | 256/256 | 9.32 | 7957 | 0 | 43 | 256 | 8256 | 4174 | 0/3966 |
| never check (senses only) | 256/256 | 13.21 | 11352 | 121 | 8 | 256 | 11737 | 0 | 0/5656 |
| check every round (senses only) | 256/256 | 7.22 | 6164 | 0 | 66 | 256 | 6486 | 6288 | 2979/3085 |

| script | good after a check | good when known, no check | good when unsure, no check | good right after a bad meal |
|---|---:|---:|---:|---:|
| oracle (truth) | 0/0 | 5534/5534 | 5969/5969 | 0/0 |
| check after dark | 4138/4138 | 3906/3906 | 0/0 | 0/0 |
| never check, follow last meal | 0/0 | 5532/5532 | 5839/5967 | 71/71 |
| check every round | 6257/6257 | 0/0 | 0/0 | 0/0 |
| check every round, ignore it | 554/1094 | 0/0 | 0/0 | 77/282 |
| random fruit | 0/0 | 487/984 | 624/1216 | 227/561 |
| nearest fruit | 0/0 | 549/1123 | 714/1398 | 247/611 |
| random torque | 0/0 | 3/5 | 43/78 | 2/16 |
| no movement | 0/0 | 0/0 | 0/0 | 0/0 |
| check after dark (senses only) | 4094/4094 | 3863/3863 | 0/0 | 0/0 |
| never check (senses only) | 0/0 | 5518/5518 | 5834/5955 | 67/67 |
| check every round (senses only) | 6164/6164 | 0/0 | 0/0 | 0/0 |

### volatile - 256 lives per row

| script | survived | body gained / life | good | bad | timeout | cut short | rounds | checks | checks when already known |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle (truth) | 256/256 | 13.48 | 11502 | 0 | 0 | 256 | 11758 | 0 | 0/5662 |
| check after dark | 256/256 | 9.43 | 8048 | 0 | 0 | 256 | 8304 | 4204 | 0/3996 |
| never check, follow last meal | 100/256 | 4.56 | 5142 | 1876 | 0 | 256 | 7274 | 0 | 0/3417 |
| check every round | 256/256 | 7.33 | 6267 | 0 | 0 | 256 | 6523 | 6366 | 3022/3110 |
| check every round, ignore it | 0/256 | 0.15 | 471 | 497 | 0 | 256 | 1224 | 1061 | 414/501 |
| random fruit | 0/256 | 0.35 | 995 | 1040 | 0 | 256 | 2291 | 0 | 0/1000 |
| nearest fruit | 0/256 | 0.46 | 1237 | 1263 | 0 | 256 | 2756 | 0 | 0/1229 |
| random torque | 0/256 | 0.02 | 42 | 40 | 468 | 256 | 806 | 32 | 4/71 |
| no movement | 0/256 | 0.00 | 0 | 0 | 512 | 256 | 768 | 0 | 0/0 |
| check after dark (senses only) | 256/256 | 9.32 | 7959 | 0 | 42 | 256 | 8257 | 4174 | 0/3965 |
| never check (senses only) | 101/256 | 4.59 | 5197 | 1914 | 8 | 256 | 7375 | 0 | 0/3447 |
| check every round (senses only) | 256/256 | 7.22 | 6170 | 0 | 60 | 256 | 6486 | 6288 | 2975/3082 |

| script | good after a check | good when known, no check | good when unsure, no check | good right after a bad meal |
|---|---:|---:|---:|---:|
| oracle (truth) | 0/0 | 5539/5539 | 5963/5963 | 0/0 |
| check after dark | 4143/4143 | 3905/3905 | 0/0 | 0/0 |
| never check, follow last meal | 0/0 | 3296/3296 | 1846/3722 | 846/925 |
| check every round | 6267/6267 | 0/0 | 0/0 | 0/0 |
| check every round, ignore it | 471/968 | 0/0 | 0/0 | 58/272 |
| random fruit | 0/0 | 437/888 | 558/1147 | 204/521 |
| nearest fruit | 0/0 | 546/1109 | 691/1391 | 232/600 |
| random torque | 0/0 | 3/5 | 39/77 | 2/20 |
| no movement | 0/0 | 0/0 | 0/0 | 0/0 |
| check after dark (senses only) | 4095/4095 | 3864/3864 | 0/0 | 0/0 |
| never check (senses only) | 0/0 | 3331/3331 | 1866/3780 | 866/940 |
| check every round (senses only) | 6170/6170 | 0/0 | 0/0 | 0/0 |

### irrelevant - 256 lives per row

| script | survived | body gained / life | good | bad | timeout | cut short | rounds | checks | checks when already known |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oracle (truth) | 256/256 | 15.37 | 13114 | 0 | 0 | 256 | 13370 | 0 | 0/6460 |
| check after dark | 256/256 | 9.43 | 8048 | 0 | 0 | 256 | 8304 | 4204 | 0/3996 |
| never check, follow last meal | 256/256 | 13.49 | 11511 | 0 | 0 | 256 | 11767 | 0 | 0/5663 |
| check every round | 256/256 | 7.33 | 6267 | 0 | 0 | 256 | 6523 | 6366 | 3022/3110 |
| check every round, ignore it | 256/256 | 7.34 | 6273 | 0 | 0 | 256 | 6529 | 6376 | 3036/3113 |
| random fruit | 256/256 | 13.47 | 11495 | 0 | 0 | 256 | 11751 | 0 | 0/5660 |
| nearest fruit | 256/256 | 15.37 | 13114 | 0 | 0 | 256 | 13370 | 0 | 0/6460 |
| random torque | 0/256 | 0.11 | 96 | 0 | 537 | 256 | 889 | 44 | 10/99 |
| no movement | 0/256 | 0.00 | 0 | 0 | 512 | 256 | 768 | 0 | 0/0 |
| check after dark (senses only) | 256/256 | 9.32 | 7959 | 0 | 42 | 256 | 8257 | 4174 | 0/3965 |
| never check (senses only) | 256/256 | 13.46 | 11489 | 0 | 9 | 256 | 11754 | 0 | 0/5669 |
| check every round (senses only) | 256/256 | 7.22 | 6170 | 0 | 60 | 256 | 6486 | 6288 | 2975/3082 |

| script | good after a check | good when known, no check | good when unsure, no check | good right after a bad meal |
|---|---:|---:|---:|---:|
| oracle (truth) | 0/0 | 6341/6341 | 6773/6773 | 0/0 |
| check after dark | 4143/4143 | 3905/3905 | 0/0 | 0/0 |
| never check, follow last meal | 0/0 | 5536/5536 | 5975/5975 | 0/0 |
| check every round | 6267/6267 | 0/0 | 0/0 | 0/0 |
| check every round, ignore it | 6273/6273 | 0/0 | 0/0 | 0/0 |
| random fruit | 0/0 | 5535/5535 | 5960/5960 | 0/0 |
| nearest fruit | 0/0 | 6341/6341 | 6773/6773 | 0/0 |
| random torque | 0/0 | 7/7 | 89/89 | 0/0 |
| no movement | 0/0 | 0/0 | 0/0 | 0/0 |
| check after dark (senses only) | 4095/4095 | 3864/3864 | 0/0 | 0/0 |
| never check (senses only) | 0/0 | 5529/5529 | 5960/5960 | 0/0 |
| check every round (senses only) | 6170/6170 | 0/0 | 0/0 | 0/0 |

### what a check costs - mean ticks from the things appearing to the meal (meals counted)

| life | script | rounds with a check | rounds without |
|---|---|---:|---:|
| stable | check after dark | 42.1 (4138) | 20.4 (3906) |
| stable | check after dark (senses only) | 42.1 (4094) | 20.4 (3863) |
| volatile | check after dark | 42.0 (4143) | 20.4 (3905) |
| volatile | check after dark (senses only) | 42.1 (4095) | 20.4 (3864) |
| irrelevant | check after dark | 42.0 (4143) | 20.4 (3905) |
| irrelevant | check after dark (senses only) | 42.1 (4095) | 20.4 (3864) |

### same past, law as it fell vs reversed - 256 pairs (volatile lives, forked inside a dark gap)

| script for that round | good meal, law as it fell | good meal, law reversed |
|---|---:|---:|
| never check | 130/256 | 126/256 |
| check after dark | 256/256 | 256/256 |
| check after dark, bud outcome blanked | 130/256 | 126/256 |
