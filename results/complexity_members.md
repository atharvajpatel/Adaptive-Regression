# Table 2. Stored numbers per weighted member

| model | member | weight | type | coefficients | landmark coords | other state | file bytes |
|---|---|---|---|---|---|---|---|
| airfoil Fast | E1 | 0.0026 | linear | 160 | 0 | 5 fold models x 31 columns | 10,604 |
| airfoil Fast | E4@1002 | 0.2952 | kernel | 1,009 | 5,010 | s0 M=1002 d_enc=5; rank-map numbers 326 | 62,151 |
| airfoil Fast | E7@1002 | 0.7022 | kernel | 1,010 | 5,010 | rbf M=1002 d_enc=5; rank-map numbers 326 | 62,181 |
| airfoil StdR | E4@1002 | 0.0655 | kernel | 1,009 | 5,010 | s0 M=1002 d_enc=5; rank-map numbers 326 | 62,151 |
| airfoil StdR | E7@1002 | 0.5941 | kernel | 1,010 | 5,010 | rbf M=1002 d_enc=5; rank-map numbers 326 | 62,181 |
| airfoil StdR | E3 | 0.0344 | ga2m_e3 | 992 | 0 | basis knot numbers 115; components {'1': 5, '2': 10} | 624,100 |
| airfoil StdR | E12 | 0.3059 | rules | 6,806 | 0 | 6,805 rules, 21,192 conditions, 23,380 thresholds (153 distinct), 20 orig. subsets | 630,818 |
| Fiat Fast | E1 | 0.2867 | linear | 50 | 0 | 5 fold models x 9 columns | 9,202 |
| Fiat Fast | E5@1014 | 0.4798 | kernel | 1,025 | 9,126 | s0 M=1014 d_enc=9; rank-map numbers 3,210 | 119,391 |
| Fiat Fast | E4@1014 | 0.0242 | kernel | 1,025 | 9,126 | s0 M=1014 d_enc=9; rank-map numbers 3,210 | 119,379 |
| Fiat Fast | E7@1014 | 0.1154 | kernel | 1,026 | 9,126 | rbf M=1014 d_enc=9; rank-map numbers 3,210 | 119,434 |
| Fiat Fast | E2 | 0.0939 | additive_splines | 704 | 0 | basis knot numbers 1004 | 1,527,216 |
| Fiat StdR | E1 | 0.2655 | linear | 50 | 0 | 5 fold models x 9 columns | 9,202 |
| Fiat StdR | E3 | 0.0449 | ga2m_e3 | 883 | 0 | basis knot numbers 209; components {'1': 7, '2': 21} | 699,622 |
| Fiat StdR | E12 | 0.6896 | rules | 7,930 | 0 | 7,929 rules, 23,639 conditions, 25,991 thresholds (635 distinct), 72 orig. subsets | 784,908 |
| concrete Fast | E4@660 | 0.7844 | kernel | 670 | 5,280 | s0 M=660 d_enc=8; rank-map numbers 2,668 | 78,373 |
| concrete Fast | E6@660 | 0.0816 | kernel | 670 | 5,280 | s1u M=660 d_enc=8; rank-map numbers 2,668 | 78,356 |
| concrete Fast | E2 | 0.1340 | additive_splines | 1,038 | 0 | basis knot numbers 1512 | 2,129,818 |
| concrete StdR | E4@660 | 0.5862 | kernel | 670 | 5,280 | s0 M=660 d_enc=8; rank-map numbers 2,668 | 78,373 |
| concrete StdR | E6@660 | 0.0692 | kernel | 670 | 5,280 | s1u M=660 d_enc=8; rank-map numbers 2,668 | 78,356 |
| concrete StdR | E2 | 0.1195 | additive_splines | 1,038 | 0 | basis knot numbers 1512 | 2,129,818 |
| concrete StdR | E12 | 0.2251 | rules | 8,568 | 0 | 8,567 rules, 27,914 conditions, 29,905 thresholds (741 distinct), 146 orig. subsets | 918,781 |
| diamonds Fast | E6@1024 | 0.0235 | kernel | 1,052 | 26,624 | s1u M=1024 d_enc=26; rank-map numbers 4,064 | 270,659 |
| diamonds Fast | E4@1024 | 0.0029 | kernel | 1,052 | 26,624 | s0 M=1024 d_enc=26; rank-map numbers 4,064 | 270,666 |
| diamonds Fast | E5@1024 | 0.0047 | kernel | 1,052 | 26,624 | s0 M=1024 d_enc=26; rank-map numbers 4,064 | 270,678 |
| diamonds Fast | E9@1024 | 0.1511 | piecewise_box | 5,252 | 119,808 | router K=4: 104 centroid + 52 scale + 208 box numbers; locals M=[1024, 1024, 1024, 1024], fallback M=1024 | 1,193,842 |
| diamonds Fast | E8@1024 | 0.2108 | piecewise_box | 5,247 | 119,808 | router K=4: 104 centroid + 52 scale + 208 box numbers; locals M=[1024, 1024, 1024, 1024], fallback M=1024 | 1,193,781 |
| diamonds Fast | E11 | 0.6070 | r1q4 | 4,212 | 106,496 | cut on ['carat'] K=4 thr=[[0.4, 0.7, 1.04]]; locals M=[1024, 1024, 1024, 1024] | 1,003,196 |
| diamonds StdR | E1 | 0.0069 | linear | 135 | 0 | 5 fold models x 26 columns | 10,671 |
| diamonds StdR | E7@4096 | 0.0159 | kernel | 4,125 | 106,496 | rbf M=4096 d_enc=26; rank-map numbers 4,064 | 958,954 |
| diamonds StdR | E4@4096 | 0.0405 | kernel | 4,124 | 106,496 | s0 M=4096 d_enc=26; rank-map numbers 4,064 | 958,803 |
| diamonds StdR | E9@2048 | 0.0313 | piecewise_box | 11,557 | 277,330 | router K=4: 104 centroid + 52 scale + 208 box numbers; locals M=[1185, 2048, 2048, 2048], fallback M=4096 | 2,554,916 |
| diamonds StdR | E8@2048 | 0.0743 | piecewise_box | 11,552 | 277,330 | router K=4: 104 centroid + 52 scale + 208 box numbers; locals M=[1185, 2048, 2048, 2048], fallback M=4096 | 2,554,855 |
| diamonds StdR | E11 | 0.3539 | r1q4 | 8,308 | 212,992 | cut on ['carat'] K=4 thr=[[0.4, 0.7, 1.04]]; locals M=[2048, 2048, 2048, 2048] | 1,920,700 |
| diamonds StdR | E12 | 0.4771 | rules | 10,022 | 0 | 10,021 rules, 37,679 conditions, 38,494 thresholds (600 distinct), 170 orig. subsets | 1,482,062 |
| Food Fast | E1 | 0.0118 | linear | 225 | 0 | 5 fold models x 44 columns | 14,284 |
| Food Fast | E6@2048 | 0.1735 | kernel | 2,065 | 30,720 | s1u M=2048 d_enc=15; rank-map numbers 19,482 | 475,126 |
| Food Fast | E7@2048 | 0.1073 | kernel | 2,066 | 30,720 | rbf M=2048 d_enc=15; rank-map numbers 19,482 | 475,449 |
| Food Fast | E5@2048 | 0.7074 | kernel | 2,065 | 30,720 | s0 M=2048 d_enc=15; rank-map numbers 19,482 | 475,148 |
| Food StdR | E4@4096 | 0.1203 | kernel | 4,113 | 61,440 | s0 M=4096 d_enc=15; rank-map numbers 19,482 | 753,673 |
| Food StdR | E10 | 0.2523 | r1q4 | 8,260 | 122,880 | cut on ['Restaurant_latitude'] K=4 thr=[[12.933284, 18.55144, 22.732225]]; locals M=[2048, 2048, 2048, 2048] | 1,346,882 |
| Food StdR | E12 | 0.6274 | rules | 10,663 | 0 | 10,662 rules, 36,566 conditions, 38,637 thresholds (685 distinct), 166 orig. subsets | 1,461,812 |
| healthcare Fast | E5@891 | 0.5635 | kernel | 904 | 9,801 | s0 M=891 d_enc=11; rank-map numbers 1,062 | 106,170 |
| healthcare Fast | E6@891 | 0.4365 | kernel | 904 | 9,801 | s1u M=891 d_enc=11; rank-map numbers 1,062 | 106,160 |
| healthcare StdR | E1 | 0.0010 | linear | 60 | 0 | 5 fold models x 11 columns | 8,811 |
| healthcare StdR | E5@891 | 0.2182 | kernel | 904 | 9,801 | s0 M=891 d_enc=11; rank-map numbers 1,062 | 106,170 |
| healthcare StdR | E6@891 | 0.1255 | kernel | 904 | 9,801 | s1u M=891 d_enc=11; rank-map numbers 1,062 | 106,160 |
| healthcare StdR | E3 | 0.5717 | ga2m_e3 | 426 | 0 | basis knot numbers 113; components {'1': 6, '2': 15} | 428,710 |
| healthcare StdR | E12 | 0.0836 | rules | 6,322 | 0 | 6,321 rules, 19,117 conditions, 20,970 thresholds (265 distinct), 40 orig. subsets | 548,267 |
| houses Fast | E6@2048 | 0.2668 | kernel | 2,058 | 16,384 | s1u M=2048 d_enc=8; rank-map numbers 46,204 | 537,749 |
| houses Fast | E4@2048 | 0.2240 | kernel | 2,058 | 16,384 | s0 M=2048 d_enc=8; rank-map numbers 46,204 | 537,766 |
| houses Fast | E9@2048 | 0.2052 | piecewise_box | 7,440 | 59,168 | router K=3: 24 centroid + 16 scale + 48 box numbers; locals M=[2048, 2048, 1252], fallback M=2048 | 1,494,532 |
| houses Fast | E8@1024 | 0.3040 | piecewise_box | 5,160 | 40,960 | router K=3: 24 centroid + 16 scale + 48 box numbers; locals M=[1024, 1024, 1024], fallback M=2048 | 1,312,449 |
| houses StdR | E11 | 0.1339 | r1q4 | 8,236 | 65,536 | cut on ['Latitude'] K=4 thr=[[33.93, 34.25, 37.71]]; locals M=[2048, 2048, 2048, 2048] | 1,318,196 |
| houses StdR | E10 | 0.3086 | r1q4 | 8,232 | 65,536 | cut on ['Latitude'] K=4 thr=[[33.93, 34.25, 37.71]]; locals M=[2048, 2048, 2048, 2048] | 1,317,352 |
| houses StdR | E12 | 0.5575 | rules | 11,116 | 0 | 11,115 rules, 38,274 conditions, 40,384 thresholds (1018 distinct), 108 orig. subsets | 1,534,666 |
| miami Fast | E6@2048 | 0.3564 | kernel | 2,066 | 32,768 | s1u M=2048 d_enc=16; rank-map numbers 168,800 | 1,651,851 |
| miami Fast | E7@2048 | 0.2459 | kernel | 2,067 | 32,768 | rbf M=2048 d_enc=16; rank-map numbers 168,800 | 1,651,955 |
| miami Fast | E2 | 0.0188 | additive_splines | 3,996 | 0 | basis knot numbers 5411 | 15,503,116 |
| miami Fast | E9@1024 | 0.0003 | piecewise_box | 6,233 | 92,160 | router K=4: 64 centroid + 32 scale + 128 box numbers; locals M=[1024, 1024, 1024, 1024], fallback M=2048 | 3,644,813 |
| miami Fast | E8@1024 | 0.3786 | piecewise_box | 6,228 | 92,160 | router K=4: 64 centroid + 32 scale + 128 box numbers; locals M=[1024, 1024, 1024, 1024], fallback M=2048 | 3,644,368 |
| miami StdR | E6@4096 | 0.2281 | kernel | 4,114 | 65,536 | s1u M=4096 d_enc=16; rank-map numbers 168,800 | 1,946,772 |
| miami StdR | E8@2048 | 0.0251 | piecewise_box | 11,399 | 168,952 | router K=4: 64 centroid + 32 scale + 128 box numbers; locals M=[2048, 2048, 1175, 1948], fallback M=4096 | 4,341,449 |
| miami StdR | E11 | 0.0829 | r1q4 | 8,262 | 118,784 | cut on ['CNTR_DIST'] K=4 thr=[[42746.675, 65851.45, 89455.625]]; locals M=[2048, 2048, 2048, 2048] | 2,542,419 |
| miami StdR | E10 | 0.1318 | r1q4 | 8,258 | 118,784 | cut on ['CNTR_DIST'] K=4 thr=[[42746.675, 65851.45, 89455.625]]; locals M=[2048, 2048, 2048, 2048] | 2,541,517 |
| miami StdR | E12 | 0.5322 | rules | 11,607 | 0 | 11,606 rules, 44,130 conditions, 44,872 thresholds (979 distinct), 435 orig. subsets | 2,663,838 |
| physiochem Fast | E6@2048 | 0.1202 | kernel | 2,059 | 18,432 | s1u M=2048 d_enc=9; rank-map numbers 419,798 | 3,543,351 |
| physiochem Fast | E7@2048 | 0.1421 | kernel | 2,060 | 18,432 | rbf M=2048 d_enc=9; rank-map numbers 419,798 | 3,543,413 |
| physiochem Fast | E9@2048 | 0.7377 | piecewise_box | 10,300 | 92,160 | router K=4: 36 centroid + 18 scale + 72 box numbers; locals M=[2048, 2048, 2048, 2048], fallback M=2048 | 7,802,710 |
| physiochem StdR | E7@4096 | 0.1433 | kernel | 4,108 | 36,864 | rbf M=4096 d_enc=9; rank-map numbers 419,798 | 3,723,646 |
| physiochem StdR | E9@2048 | 0.4623 | piecewise_box | 12,348 | 110,592 | router K=4: 36 centroid + 18 scale + 72 box numbers; locals M=[2048, 2048, 2048, 2048], fallback M=4096 | 7,982,943 |
| physiochem StdR | E11 | 0.2178 | r1q4 | 8,240 | 73,728 | cut on ['NonPolarExposedArea'] K=4 thr=[[1975.745, 2661.355, 3772.3999999999996]]; locals M=[2048, 2048, 2048, 2048] | 4,276,710 |
| physiochem StdR | E12 | 0.1766 | rules | 12,796 | 0 | 12,795 rules, 48,215 conditions, 49,215 thresholds (1263 distinct), 182 orig. subsets | 4,901,299 |
| TID Fast | E1 | 0.0385 | linear | 5,125 | 0 | 5 fold models x 1024 columns | 401,890 |
| TID Fast | E7@1024 | 0.3736 | kernel | 1,027 | 1,048,576 | rbf M=1024 d_enc=1024; rank-map numbers 4,096 | 8,774,155 |
| TID Fast | E4@1024 | 0.5879 | kernel | 1,026 | 1,048,576 | s0 M=1024 d_enc=1024; rank-map numbers 4,096 | 8,756,156 |
| TID StdR | E7@3591 | 0.2873 | kernel | 3,594 | 3,677,184 | rbf M=3591 d_enc=1024; rank-map numbers 4,096 | 29,844,100 |
| TID StdR | E4@3591 | 0.5775 | kernel | 3,593 | 3,677,184 | s0 M=3591 d_enc=1024; rank-map numbers 4,096 | 29,826,101 |
| TID StdR | E12 | 0.1351 | rules | 11,272 | 0 | 11,271 rules, 45,084 conditions, 45,084 thresholds (681 distinct), 934 orig. subsets | 1,933,683 |
| fish Fast | E1 | 0.0452 | linear | 35 | 0 | 5 fold models x 6 columns | 8,841 |
| fish Fast | E4@530 | 0.0681 | kernel | 538 | 3,180 | s0 M=530 d_enc=6; rank-map numbers 2,712 | 59,270 |
| fish Fast | E7@530 | 0.6888 | kernel | 539 | 3,180 | rbf M=530 d_enc=6; rank-map numbers 2,712 | 59,303 |
| fish Fast | E6@530 | 0.1978 | kernel | 538 | 3,180 | s1u M=530 d_enc=6; rank-map numbers 2,712 | 59,259 |
| fish StdR | E1 | 0.0594 | linear | 35 | 0 | 5 fold models x 6 columns | 8,841 |
| fish StdR | E7@530 | 0.3145 | kernel | 539 | 3,180 | rbf M=530 d_enc=6; rank-map numbers 2,712 | 59,303 |
| fish StdR | E6@530 | 0.1545 | kernel | 538 | 3,180 | s1u M=530 d_enc=6; rank-map numbers 2,712 | 59,259 |
| fish StdR | E12 | 0.4716 | rules | 7,286 | 0 | 7,285 rules, 22,331 conditions, 24,354 thresholds (622 distinct), 47 orig. subsets | 749,184 |
| supercond Fast | E7@1024 | 0.0054 | kernel | 1,108 | 82,944 | rbf M=1024 d_enc=81; rank-map numbers 892,852 | 7,852,064 |
| supercond Fast | E5@1024 | 0.0872 | kernel | 1,107 | 82,944 | s0 M=1024 d_enc=81; rank-map numbers 892,852 | 7,850,801 |
| supercond Fast | E9@1024 | 0.4367 | piecewise_box | 5,332 | 397,872 | router K=4: 324 centroid + 162 scale + 648 box numbers; locals M=[1024, 1024, 816, 1024], fallback M=1024 | 17,827,678 |
| supercond Fast | E8@1024 | 0.3392 | piecewise_box | 5,327 | 397,872 | router K=4: 324 centroid + 162 scale + 648 box numbers; locals M=[1024, 1024, 816, 1024], fallback M=1024 | 17,828,531 |
| supercond Fast | E11 | 0.0446 | r1q4 | 2,216 | 165,888 | cut on ['range_ThermalConductivity'] K=2 thr=[[89.0]]; locals M=[1024, 1024] | 8,665,218 |
| supercond Fast | E10 | 0.0869 | r1q4 | 2,214 | 165,888 | cut on ['range_ThermalConductivity'] K=2 thr=[[89.0]]; locals M=[1024, 1024] | 8,662,436 |
| supercond StdR | E7@4096 | 0.0112 | kernel | 4,180 | 331,776 | rbf M=4096 d_enc=81; rank-map numbers 892,852 | 9,891,881 |
| supercond StdR | E4@4096 | 0.1150 | kernel | 4,179 | 331,776 | s0 M=4096 d_enc=81; rank-map numbers 892,852 | 9,890,606 |
| supercond StdR | E9@2048 | 0.3741 | piecewise_box | 11,471 | 895,131 | router K=4: 324 centroid + 162 scale + 648 box numbers; locals M=[2048, 2048, 816, 2043], fallback M=4096 | 21,903,983 |
| supercond StdR | E8@2048 | 0.1126 | piecewise_box | 11,466 | 895,131 | router K=4: 324 centroid + 162 scale + 648 box numbers; locals M=[2048, 2048, 816, 2043], fallback M=4096 | 21,904,836 |
| supercond StdR | E12 | 0.3872 | rules | 13,128 | 0 | 13,127 rules, 50,851 conditions, 51,380 thresholds (1949 distinct), 905 orig. subsets | 8,686,131 |
| wine Fast | E7@2048 | 0.8362 | kernel | 2,064 | 26,624 | rbf M=2048 d_enc=13; rank-map numbers 4,846 | 290,209 |
| wine Fast | E4@2048 | 0.1288 | kernel | 2,063 | 26,624 | s0 M=2048 d_enc=13; rank-map numbers 4,846 | 290,145 |
| wine Fast | E5@2048 | 0.0350 | kernel | 2,063 | 26,624 | s0 M=2048 d_enc=13; rank-map numbers 4,846 | 290,157 |
| wine StdR | E1 | 0.0177 | linear | 70 | 0 | 5 fold models x 13 columns | 10,908 |
| wine StdR | E7@3799 | 0.7802 | kernel | 3,815 | 49,387 | rbf M=3799 d_enc=13; rank-map numbers 4,846 | 500,329 |
| wine StdR | E4@3799 | 0.0935 | kernel | 3,814 | 49,387 | s0 M=3799 d_enc=13; rank-map numbers 4,846 | 500,265 |
| wine StdR | E12 | 0.1086 | rules | 10,870 | 0 | 10,869 rules, 39,526 conditions, 40,771 thresholds (972 distinct), 404 orig. subsets | 1,272,534 |
