# How complex is a fitted Adaptive Regression (AR) model?

This report measures the 26 models of the TabArena-Lite regression run: 13 tasks, `AR_StandardR` (Standard + R, "StdR"
in the tables) and `AR_Fast`. They are the exact models behind the reported scores. Nothing was refitted, and no test
label was used.

## Findings

1. **The decomposition is exact for every member type (E1 to E12).** The sum of the terms matches the stored test
   predictions to 1.1e-9 relative or better on all 26 models (128 to 500 test rows each, table 4).
2. **Main effects and pairs carry most of the prediction on 11 of 13 tasks.** There, the model cut to order ≤ 2 has an
   R² of at least 0.91 against the full model. The median over the 13 tasks is 0.979 (Standard + R) and 0.994 (Fast).
3. **Two tasks need higher orders.** On `physiochemical_protein`, order ≤ 2 gives an R² of only 0.55 (Standard + R) and
   0.56 (Fast). On `wine_quality` it gives 0.66 and 0.80. A picture of main effects and pairs is not a faithful summary
   of these models.
4. **Main effects alone are often not enough.** Order ≤ 1 has an R² below 0.7 on 6 of 13 tasks (Standard + R), and is
   negative on `physiochemical_protein`.
5. **Few feature subsets dominate when there are few features.** With 12 features or fewer, 2 to 8 subsets hold 80 % of
   the subset energy (Standard + R). `QSAR-TID-11` has 1 024 features and needs 115.

So AR is exactly decomposable on every task, but it is not always simple. The full predictor is always the sum of all
its terms; the cut models below only measure where the prediction comes from.

## Fidelity of the model cut at an interaction order

R² of the order ≤ k model against the full model, on 500 to 1 025 real training rows (686 for concrete). Region
constants are kept (table 6 shows the effect of removing them). An R² is negative when the cut model is worse than a
constant.

| task | features | Standard + R: ≤1 | ≤2 | ≤3 | Fast: ≤1 | ≤2 | ≤3 |
|---|---|---|---|---|---|---|---|
| healthcare_insurance_expenses | 6 | 0.875 | 1.000 | 1.000 | 0.886 | 1.000 | 1.000 |
| Another-Dataset-on-used-Fiat-500 | 7 | 0.975 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 |
| diamonds | 9 | 0.960 | 0.997 | 1.000 | 0.973 | 0.999 | 1.000 |
| QSAR_fish_toxicity | 6 | 0.959 | 0.996 | 1.000 | 0.965 | 0.995 | 1.000 |
| concrete_compressive_strength | 8 | 0.947 | 0.995 | 1.000 | 0.945 | 0.994 | 1.000 |
| miami_housing | 15 | 0.803 | 0.992 | 1.000 | 0.767 | 0.999 | 1.000 |
| houses | 8 | 0.663 | 0.979 | 0.999 | 0.197 | 0.990 | 0.999 |
| Food_Delivery_Time | 9 | 0.429 | 0.973 | 0.998 | 0.077 | 1.000 | 1.000 |
| superconductivity | 81 | 0.794 | 0.935 | 0.977 | 0.889 | 0.952 | 0.977 |
| QSAR-TID-11 | 1024 | 0.506 | 0.925 | 0.981 | 0.727 | 0.954 | 0.988 |
| airfoil_self_noise | 5 | 0.413 | 0.923 | 0.991 | 0.424 | 0.913 | 0.988 |
| wine_quality | 12 | 0.371 | 0.658 | 0.836 | 0.573 | 0.805 | 0.921 |
| physiochemical_protein | 9 | −0.672 | 0.546 | 0.806 | −0.806 | 0.556 | 0.820 |

![Fidelity by interaction order](figures/fig_fidelity_by_order.png)

![Subsets needed](figures/fig_subsets_needed.png)

## Method

- **Reference distribution μ.** The product of the training marginals of the original features. A categorical feature
  is one factor: all its one-hot columns stay together.
- **Terms.** Functional-ANOVA (purified) terms under μ. A term F_S depends on the features S only, and averages to zero
  over each of them.
- **Energy.** The variance of a term under μ, from 500 to 2 000 rows drawn from μ. Inside each row the terms are exact.
  μ breaks the correlation between features. Energy shares can therefore differ from importance on real rows.
  `Food_Delivery_Time` shows this: the coordinates have large separate main effects that mostly cancel on real rows.
- **Order totals.** Newton identities on the product kernels. They were checked against brute force or a dynamic
  program (table 5).
- **Piecewise members (E8 to E11).** Each region has its own decomposition. The region constant is the part of the
  prediction that changes only with the region; it is reported as a separate component.
- **More than 12 features.** Not every subset can be listed. The counts use the main effects, the 50 strongest pairs and
  one item for the rest (marked *).
- All numbers are for the score before the clip to the training target range.

## Learned functions

Each figure shows functions computed from a benchmarked Standard + R model. The plotted values are in the CSV file next
to each figure. A term shows what the model computes. It is not a causal effect.

### healthcare_insurance_expenses

Smoking has the largest share of the subset energy (0.73), then BMI × smoking (0.12) and age (0.10). For smokers the
prediction rises steeply near a BMI of 30; for nonsmokers it is almost flat.

![Healthcare](figures/fig_healthcare.png)

### airfoil_self_noise

Frequency (0.40), frequency × suction-side displacement thickness (0.16) and frequency × chord length (0.11) lead.

![Airfoil](figures/fig_airfoil.png)

### concrete_compressive_strength

Cement (0.42), age (0.27) and blast-furnace slag (0.17) lead.

![Concrete](figures/fig_concrete.png)

### diamonds

Carat leads (0.71). The prediction can jump at the region cuts (carat 0.4, 0.7 and 1.04).

![Diamonds](figures/fig_diamonds.png)

### QSAR-TID-11

The aggregate C_a holds every term that contains feature a. It is exact, without listing the 2^1024 − 1 possible
subsets. All 1 024 aggregates of one row take 63 s (Fast) and 979 s (Standard + R) on 6 CPU threads. Aggregates overlap:
an interaction counts for each of its features.

![QSAR-TID-11](figures/fig_tid.png)

## Tables

### Table 1. Size

"Potential subsets" is a capacity, not a count of used terms. "orig" counts original features and "enc" counts encoded
columns.

| model | D orig / enc | members (w>0) | max order | potential subsets orig / enc | nonzero / material(95 %) subsets (orig) | coefficients | landmark coords | serialized bytes (members + rules) | routing-state combinations (shared; independent) |
|---|---|---|---|---|---|---|---|---|---|
| airfoil Fast | 5 / 5 | E1 E4@1002 E7@1002 | 5 | 2^5-1 / 2^5-1 | 31 / 10 | 2,179 | 10,020 | 134,936 | 1 (1) |
| airfoil StdR | 5 / 5 | E4@1002 E7@1002 E3 E12 | 5 | 2^5-1 / 2^5-1 | 31 / 9 | 9,817 | 10,020 | 1,379,250 | 1 (1) |
| Fiat Fast | 7 / 9 | E1 E5@1014 E4@1014 E7@1014 E2 | 7 | 2^7-1 / 2^9-1 | 61 / 2 | 3,830 | 27,378 | 1,894,622 | 1 (1) |
| Fiat StdR | 7 / 9 | E1 E3 E12 | 4 | 98 / 255 | 83 / 2 | 8,863 | 0 | 1,493,732 | 1 (1) |
| concrete Fast | 8 / 8 | E4@660 E6@660 E2 | 8 | 2^8-1 / 2^8-1 | 255 / 7 | 2,378 | 10,560 | 2,286,547 | 1 (1) |
| concrete StdR | 8 / 8 | E4@660 E6@660 E2 E12 | 8 | 2^8-1 / 2^8-1 | 255 / 6 | 10,946 | 10,560 | 3,205,328 | 1 (1) |
| diamonds Fast | 9 / 26 | E6@1024 E4@1024 E5@1024 E9@1024 E8@1024 E11 | 9 | 2^9-1 / 2^26-1 | 414 / 5 | 17,867 | 425,984 | 4,202,822 | 20 (100) |
| diamonds StdR | 9 / 26 | E1 E7@4096 E4@4096 E9@2048 E8@2048 E11 E12 | 9 | 2^9-1 / 2^26-1 | 382 / 5 | 49,823 | 980,644 | 10,440,961 | 20 (100) |
| Food Fast | 9 / 15 | E1 E6@2048 E7@2048 E5@2048 | 9 | 2^9-1 / 2^15-1 | 214 / 6 | 6,421 | 92,160 | 1,440,007 | 1 (1) |
| Food StdR | 9 / 15 | E4@4096 E10 E12 | 9 | 2^9-1 / 2^15-1 | 207 / 4 | 23,036 | 184,320 | 3,562,367 | 4 (4) |
| healthcare Fast | 6 / 11 | E5@891 E6@891 | 2 | 21 / 66 | 21 / 4 | 1,808 | 19,602 | 212,330 | 1 (1) |
| healthcare StdR | 6 / 11 | E1 E5@891 E6@891 E3 E12 | 4 | 56 / 561 | 55 / 3 | 8,616 | 19,602 | 1,198,118 | 1 (1) |
| houses Fast | 8 / 8 | E6@2048 E4@2048 E9@2048 E8@1024 | 8 | 2^8-1 / 2^8-1 | 254 / 10 | 16,716 | 132,896 | 3,882,496 | 4 (16) |
| houses StdR | 8 / 8 | E11 E10 E12 | 8 | 2^8-1 / 2^8-1 | 254 / 7 | 27,584 | 131,072 | 4,170,214 | 4 (16) |
| miami Fast | 15 / 16 | E6@2048 E7@2048 E2 E9@1024 E8@1024 | 15 | 2^15-1 / 2^16-1 | mains 15, top-50 pairs 105 / 29* | 20,590 | 249,856 | 26,096,103 | 5 (25) |
| miami StdR | 15 / 16 | E6@4096 E8@2048 E11 E10 E12 | 15 | 2^15-1 / 2^16-1 | mains 15, top-50 pairs 105 / 35* | 43,640 | 472,056 | 14,035,995 | 20 (80) |
| physiochem Fast | 9 / 9 | E6@2048 E7@2048 E9@2048 | 9 | 2^9-1 / 2^9-1 | 511 / 28 | 14,419 | 129,024 | 14,889,474 | 5 (5) |
| physiochem StdR | 9 / 9 | E7@4096 E9@2048 E11 E12 | 9 | 2^9-1 / 2^9-1 | 511 / 40 | 37,492 | 221,184 | 20,884,598 | 20 (20) |
| TID Fast | 1024 / 1024 | E1 E7@1024 E4@1024 | 1024 | 2^1024-1 / 2^1024-1 | mains 1020, top-50 pairs 1222 / 313* | 7,178 | 2,097,152 | 17,932,201 | 1 (1) |
| TID StdR | 1024 / 1024 | E7@3591 E4@3591 E12 | 1024 | 2^1024-1 / 2^1024-1 | mains 1021, top-50 pairs 1225 / 333* | 18,459 | 7,354,368 | 61,603,884 | 1 (1) |
| fish Fast | 6 / 6 | E1 E4@530 E7@530 E6@530 | 6 | 2^6-1 / 2^6-1 | 63 / 5 | 1,650 | 9,540 | 186,673 | 1 (1) |
| fish StdR | 6 / 6 | E1 E7@530 E6@530 E12 | 6 | 2^6-1 / 2^6-1 | 63 / 5 | 8,398 | 6,360 | 876,587 | 1 (1) |
| supercond Fast | 81 / 81 | E7@1024 E5@1024 E9@1024 E8@1024 E11 E10 | 81 | 2^81-1 / 2^81-1 | mains 81, top-50 pairs 1225 / 42* | 17,304 | 1,293,408 | 68,686,728 | 10 (100) |
| supercond StdR | 81 / 81 | E7@4096 E4@4096 E9@2048 E8@2048 E12 | 81 | 2^81-1 / 2^81-1 | mains 81, top-50 pairs 1225 / 42* | 44,424 | 2,453,814 | 72,277,437 | 5 (25) |
| wine Fast | 12 / 13 | E7@2048 E4@2048 E5@2048 | 12 | 2^12-1 / 2^13-1 | 4017 / 10 | 6,190 | 79,872 | 870,511 | 1 (1) |
| wine StdR | 12 / 13 | E1 E7@3799 E4@3799 E12 | 12 | 2^12-1 / 2^13-1 | 4082 / 20 | 18,569 | 98,774 | 2,284,036 | 1 (1) |

(*) D > 12: the material count treats the unenumerated rest as one item.

### Table 3. Energy by order and dominant subsets

`o1` to `o≥4`: share of the summed component variance by interaction order. `R² ≤k`: the fidelity above. `n80` to `n99`:
subsets needed for 80 to 99 % of the subset energy.

| model | N μ / train | o1 | o2 | o3 | o≥4 | region const | cross-cov / Var s | R² ≤1 | R² ≤2 | R² ≤3 | n80 / n90 / n95 / n99 | top terms (share) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| airfoil Fast | 2000 / 1002 | 0.655 | 0.314 | 0.0275 | 3.8e-03 | 0.000 | +0.013 | 0.424 | 0.9126 | 0.9881 | 5 / 7 / 10 / 19 | frequency 0.396; frequency·suction-side-displacement-thickness 0.138; frequency·chord-length 0.132; chord-length 0.101; suction-side-displacement-thickness 0.057 |
| airfoil StdR | 2000 / 1002 | 0.665 | 0.308 | 0.0245 | 2.7e-03 | 0.000 | +0.009 | 0.413 | 0.9232 | 0.9907 | 5 / 7 / 9 / 18 | frequency 0.398; frequency·suction-side-displacement-thickness 0.155; frequency·chord-length 0.111; chord-length 0.103; attack-angle 0.092 |
| Fiat Fast | 2000 / 1025 | 1.000 | 0.000 | 0.0000 | 5.6e-15 | 0.000 | +0.001 | 1.000 | 1.0000 | 1.0000 | 2 / 2 / 2 / 4 | age_in_days 0.673; km 0.307; lon 0.008; model 0.007; lat 0.004 |
| Fiat StdR | 2000 / 1025 | 0.971 | 0.027 | 0.0014 | 1.9e-05 | 0.000 | -0.007 | 0.975 | 0.9977 | 1.0000 | 2 / 2 / 2 / 8 | age_in_days 0.513; km 0.440; age_in_days·km 0.013; lat 0.006; model 0.006 |
| concrete Fast | 2000 / 686 | 0.963 | 0.035 | 0.0018 | 5.5e-05 | 0.000 | +0.013 | 0.945 | 0.9944 | 0.9998 | 3 / 5 / 7 / 17 | Cement 0.428; Age 0.228; BlastFurnaceSlag 0.189; FlyAsh 0.048; Water 0.030 |
| concrete StdR | 2000 / 686 | 0.966 | 0.032 | 0.0015 | 4.5e-05 | 0.000 | +0.010 | 0.947 | 0.9952 | 0.9999 | 3 / 4 / 6 / 17 | Cement 0.420; Age 0.267; BlastFurnaceSlag 0.172; Water 0.045; FlyAsh 0.034 |
| diamonds Fast | 1000 / 1000 | 0.671 | 0.023 | 0.0002 | 8.6e-07 | 0.305 | +0.372 | 0.973 | 0.9994 | 1.0000 | 2 / 4 / 5 / 15 | carat 0.683; clarity 0.118; y 0.082; color 0.049; x 0.022 |
| diamonds StdR | 1000 / 1000 | 0.866 | 0.035 | 0.0019 | 2.8e-05 | 0.097 | +0.317 | 0.960 | 0.9969 | 0.9996 | 2 / 4 / 5 / 16 | carat 0.711; y 0.095; clarity 0.094; color 0.039; color·clarity 0.014 |
| Food Fast | 1000 / 1000 | 0.965 | 0.035 | 0.0000 | 9.5e-10 | 0.000 | -0.003 | 0.077 | 0.9999 | 1.0000 | 4 / 4 / 6 / 10 | Delivery_location_longitude 0.304; Restaurant_longitude 0.250; Restaurant_latitude 0.187; Delivery_location_latitude 0.179; Delivery_person_Ratings 0.028 |
| Food StdR | 1000 / 1000 | 1.000 | 0.000 | 0.0000 | 4.5e-07 | 0.000 | -0.001 | 0.429 | 0.9731 | 0.9983 | 3 / 3 / 4 / 4 | Delivery_location_longitude 0.411; Restaurant_longitude 0.346; Delivery_location_latitude 0.181; Restaurant_latitude 0.061; Delivery_person_Ratings 0.000 |
| healthcare Fast | 2000 / 892 | 0.883 | 0.117 | 0.0000 | 0.0e+00 | 0.000 | -0.057 | 0.886 | 1.0000 | 1.0000 | 2 / 3 / 4 / 5 | smoker 0.736; bmi·smoker 0.108; age 0.104; bmi 0.035; children 0.008 |
| healthcare StdR | 2000 / 892 | 0.874 | 0.126 | 0.0000 | 8.2e-08 | 0.000 | -0.060 | 0.875 | 1.0000 | 1.0000 | 2 / 3 / 3 / 5 | smoker 0.730; bmi·smoker 0.119; age 0.104; bmi 0.033; children 0.007 |
| houses Fast | 1000 / 1000 | 0.843 | 0.155 | 0.0003 | 1.2e-05 | 0.002 | +0.011 | 0.197 | 0.9903 | 0.9992 | 3 / 5 / 10 / 24 | Longitude 0.367; Latitude 0.362; Latitude·Longitude 0.101; MedianIncome 0.044; TotalRooms 0.036 |
| houses StdR | 1000 / 1000 | 0.860 | 0.055 | 0.0020 | 4.0e-05 | 0.084 | -0.143 | 0.663 | 0.9787 | 0.9995 | 2 / 5 / 7 / 18 | Latitude 0.485; Longitude 0.321; MedianIncome 0.046; TotalRooms 0.046; Latitude·Longitude 0.030 |
| miami Fast | 1000 / 1000 | 0.848 | 0.150 | 0.0001 | 4.7e-08 | 0.001 | -0.005 | 0.767 | 0.9992 | 1.0000 | 7 / 16 / 29 / 59* | LATITUDE 0.259; CNTR_DIST 0.204; LONGITUDE 0.171; (rest) 0.086; SUBCNTR_DI 0.042 |
| miami StdR | 1000 / 1000 | 0.762 | 0.212 | 0.0040 | 2.4e-04 | 0.021 | +0.096 | 0.803 | 0.9922 | 0.9996 | 10 / 20 / 35 / 65* | LONGITUDE 0.199; LATITUDE 0.183; TOT_LVG_AREA 0.118; CNTR_DIST 0.083; LATITUDE·LONGITUDE 0.049 |
| physiochem Fast | 1000 / 1000 | 0.345 | 0.608 | 0.0129 | 2.9e-03 | 0.031 | -0.052 | -0.806 | 0.5561 | 0.8202 | 14 / 21 / 28 / 67 | TotalSurfaceArea·NonPolarExposedArea 0.116; NonPolarExposedArea 0.092; TotalSurfaceArea·AvgDeviationExposedArea 0.088; TotalSurfaceArea·FracExposedNonPolarResidue 0.076; TotalSurfaceArea 0.075 |
| physiochem StdR | 1000 / 1000 | 0.778 | 0.153 | 0.0383 | 6.7e-03 | 0.023 | +0.061 | -0.672 | 0.5459 | 0.8061 | 8 / 20 / 40 / 114 | NonPolarExposedArea 0.232; FracExposedNonPolarPart 0.161; MassWeightedExposedArea 0.148; TotalSurfaceArea 0.122; SpatialDistNK 0.046 |
| TID Fast | 500 / 500 | 0.983 | 0.017 | 0.0001 | 5.7e-07 | 0.000 | -0.012 | 0.727 | 0.9540 | 0.9876 | 107 / 205 / 313 / 566* | FCFP6_1024_346 0.120; FCFP6_1024_491 0.065; FCFP6_1024_708 0.043; FCFP6_1024_727 0.038; FCFP6_1024_907 0.032 |
| TID StdR | 500 / 500 | 0.955 | 0.045 | 0.0006 | 1.1e-05 | 0.000 | -0.020 | 0.506 | 0.9254 | 0.9810 | 115 / 212 / 333 / 639* | FCFP6_1024_346 0.124; (rest) 0.080; FCFP6_1024_491 0.055; FCFP6_1024_727 0.027; FCFP6_1024_708 0.024 |
| fish Fast | 2000 / 604 | 0.974 | 0.023 | 0.0029 | 1.9e-04 | 0.000 | -0.008 | 0.965 | 0.9951 | 0.9997 | 3 / 5 / 5 / 12 | SM1_Dz(Z) 0.347; MLOGP 0.339; CIC0 0.115; GATS1i 0.086; NdsCH 0.083 |
| fish StdR | 2000 / 604 | 0.969 | 0.029 | 0.0022 | 6.0e-05 | 0.000 | -0.002 | 0.959 | 0.9963 | 0.9999 | 3 / 5 / 5 / 12 | MLOGP 0.346; SM1_Dz(Z) 0.343; CIC0 0.120; GATS1i 0.090; NdsCH 0.067 |
| supercond Fast | 600 / 600 | 0.989 | 0.001 | 0.0000 | 3.9e-07 | 0.010 | -0.014 | 0.889 | 0.9516 | 0.9772 | 16 / 27 / 42 / 63* | wtd_mean_fie 0.148; wtd_gmean_fie 0.121; wtd_mean_atomic_radius 0.083; wtd_gmean_atomic_radius 0.076; mean_Valence 0.069 |
| supercond StdR | 600 / 600 | 0.975 | 0.011 | 0.0030 | 3.4e-04 | 0.010 | +0.002 | 0.794 | 0.9354 | 0.9765 | 19 / 31 / 42 / 69* | mean_Valence 0.085; entropy_Valence 0.082; wtd_mean_fie 0.075; gmean_Valence 0.065; gmean_atomic_radius 0.057 |
| wine Fast | 1000 / 1000 | 0.966 | 0.026 | 0.0062 | 1.4e-03 | 0.000 | +0.001 | 0.573 | 0.8047 | 0.9211 | 5 / 7 / 10 / 54 | density 0.313; residual_sugar 0.186; volatile_acidity 0.131; alcohol 0.115; free_sulfur_dioxide 0.082 |
| wine StdR | 1000 / 1000 | 0.931 | 0.047 | 0.0168 | 5.1e-03 | 0.000 | +0.008 | 0.371 | 0.6577 | 0.8361 | 6 / 9 / 20 / 181 | density 0.304; residual_sugar 0.182; volatile_acidity 0.120; alcohol 0.110; free_sulfur_dioxide 0.083 |

### Table 4. Reconstruction

| model | train rows: max rel (pointwise) sum vs member values | test rows checked / n_test | test: max rel (pointwise) vs stored prediction | test: max abs | worst member type (max rel to member scale) |
|---|---|---|---|---|---|
| airfoil Fast | 1.3e-13 | 500 / 501 | 1.4e-13 | 1.7e-11 | E4/kernel 3.6e-13 |
| airfoil StdR | 3.1e-14 | 500 / 501 | 3.0e-14 | 3.7e-12 | E4/kernel 3.6e-13 |
| Fiat Fast | 2.2e-14 | 500 / 513 | 3.3e-14 | 2.1e-10 | E4/kernel 2.7e-13 |
| Fiat StdR | 7.8e-16 | 500 / 513 | 1.0e-15 | 3.6e-12 | E3/ga2m 8.1e-16 |
| concrete Fast | 1.5e-11 | 344 / 344 | 8.3e-12 | 7.9e-11 | E6/kernel 2.4e-11 |
| concrete StdR | 1.2e-11 | 344 / 344 | 7.3e-12 | 6.7e-11 | E6/kernel 2.4e-11 |
| diamonds Fast | 4.6e-10 | 500 / 17980 | 2.8e-10 | 2.0e-07 | E6/kernel 6.2e-10 |
| diamonds StdR | 1.4e-10 | 500 / 17980 | 1.7e-10 | 2.1e-07 | E9/piecewise_box 1.8e-09 |
| Food Fast | 9.6e-10 | 500 / 15151 | 2.3e-10 | 5.8e-09 | E6/kernel 2.6e-09 |
| Food StdR | 4.4e-12 | 500 / 15151 | 4.3e-12 | 8.4e-11 | E4/kernel 1.7e-11 |
| healthcare Fast | 5.6e-12 | 446 / 446 | 3.5e-12 | 1.7e-08 | E6/kernel 1.2e-12 |
| healthcare StdR | 1.7e-12 | 446 / 446 | 8.9e-13 | 4.8e-09 | E6/kernel 1.2e-12 |
| houses Fast | 2.5e-11 | 500 / 6880 | 1.6e-11 | 2.0e-10 | E6/kernel 8.2e-11 |
| houses StdR | 3.2e-13 | 500 / 6880 | 3.1e-13 | 3.7e-12 | E11/routed 2.2e-12 |
| miami Fast | 6.1e-10 | 500 / 4592 | 3.0e-10 | 5.8e-05 | E9/piecewise_box 2.8e-10 |
| miami StdR | 2.9e-10 | 500 / 4592 | 7.3e-11 | 1.7e-05 | E6/kernel 5.9e-11 |
| physiochem Fast | 2.0e-08 | 500 / 15244 | 1.1e-09 | 2.0e-09 | E6/kernel 1.3e-09 |
| physiochem StdR | 2.1e-11 | 500 / 15244 | 5.9e-12 | 1.6e-11 | E7/kernel 1.2e-11 |
| TID Fast | 9.7e-13 | 128 / 1914 | 7.9e-13 | 4.0e-12 | E4/kernel 7.2e-13 |
| TID StdR | 2.0e-13 | 128 / 1914 | 2.5e-13 | 2.2e-12 | E4/kernel 3.5e-13 |
| fish Fast | 1.9e-15 | 303 / 303 | 1.6e-15 | 5.3e-15 | E6/kernel 5.0e-15 |
| fish StdR | 1.1e-15 | 303 / 303 | 1.2e-15 | 4.4e-15 | E6/kernel 4.9e-15 |
| supercond Fast | 3.2e-12 | 200 / 7088 | 1.1e-12 | 5.6e-12 | E11/routed 7.6e-13 |
| supercond StdR | 9.0e-13 | 200 / 7088 | 1.7e-12 | 1.9e-11 | E7/kernel 8.1e-13 |
| wine Fast | 8.8e-15 | 500 / 2166 | 3.9e-15 | 2.6e-14 | E4/kernel 1.0e-14 |
| wine StdR | 2.0e-15 | 500 / 2166 | 1.4e-15 | 7.1e-15 | E4/kernel 4.8e-15 |

### Table 5. Checks of the method

| model | Newton vs brute force / DP (worst rel) | factorized C_a vs reference | C_a all features, 1 row (s) | one feature, single-feature routine (s) | peak RSS (GB) | wall (s) |
|---|---|---|---|---|---|---|
| airfoil Fast | all subsets: 5.0e-13 (E4@1002) | brute force: 2.7e-14 rel SD | 0.259 | 0.064 | 1.217 | 78.0 |
| airfoil StdR | all subsets: 5.0e-13 (E4@1002) | brute force: 2.2e-14 rel SD | 0.424 | 0.08 | 1.416 | 105.0 |
| Fiat Fast | all subsets: 2.6e-13 (E4@1014) | brute force: 2.6e-15 rel SD | 0.519 | 0.128 | 1.445 | 92.0 |
| Fiat StdR | all subsets: 1.7e-16 (E3) | brute force: 2.2e-15 rel SD | 0.022 | 0.016 | 1.126 | 10.0 |
| concrete Fast | all subsets: 5.7e-15 (E6@660) | brute force: 3.3e-15 rel SD | 0.149 | 0.026 | 1.255 | 29.0 |
| concrete StdR | all subsets: 5.7e-15 (E6@660) | brute force: 2.7e-15 rel SD | 0.26 | 0.036 | 1.299 | 52.0 |
| diamonds Fast | all subsets: 5.5e-12 (E9@1024) | brute force: 3.9e-13 rel SD | 1.437 | 0.184 | 1.577 | 254.0 |
| diamonds StdR | all subsets: 3.0e-11 (E9@2048) | brute force: 2.6e-12 rel SD | 15.109 | 1.384 | 1.887 | 1974.0 |
| Food Fast | all subsets: 4.4e-12 (E7@2048) | brute force: 3.0e-13 rel SD | 1.278 | 0.232 | 1.502 | 95.0 |
| Food StdR | all subsets: 1.1e-11 (E4@4096) | brute force: 7.7e-15 rel SD | 13.313 | 1.089 | 1.97 | 1477.0 |
| healthcare Fast | all subsets: 1.2e-14 (E6@891) | brute force: 1.4e-14 rel SD | 0.155 | 0.047 | 1.407 | 15.0 |
| healthcare StdR | all subsets: 1.2e-14 (E6@891) | brute force: 4.4e-15 rel SD | 0.303 | 0.136 | 1.436 | 26.0 |
| houses Fast | all subsets: 4.9e-12 (E9@2048) | brute force: 2.2e-12 rel SD | 1.885 | 0.2 | 1.439 | 391.0 |
| houses StdR | all subsets: 4.2e-13 (E11) | brute force: 1.8e-13 rel SD | 2.697 | 0.263 | 2.156 | 381.0 |
| miami Fast | DP: 5.6e-11 (E7@2048) | single-feature routine, 1 row: abs 2.8e-06 | 2.853 | 0.204 | 1.409 | 145.0 |
| miami StdR | DP: 5.4e-12 (E11) | single-feature routine, 1 row: abs 7.3e-07 | 21.387 | 1.017 | 2.089 | 962.0 |
| physiochem Fast | all subsets: 8.3e-12 (E6@2048) | brute force: 2.3e-11 rel SD | 0.014 | 0.009 | 1.237 | 33.0 |
| physiochem StdR | all subsets: 1.5e-12 (E7@4096) | brute force: 1.7e-12 rel SD | 0.03 | 0.015 | 2.018 | 98.0 |
| TID Fast | DP: 1.3e-12 (E4@1024) | single-feature routine, 1 row: abs 4.3e-14 | 62.822 | 2.065 | 1.93 | 714.0 |
| TID StdR | DP: 6.6e-13 (E4@3591) | single-feature routine, 1 row: abs 3.6e-14 | 978.722 | 20.582 | 4.463 | 7803.0 |
| fish Fast | all subsets: 1.6e-15 (E4@530) | brute force: 1.2e-15 rel SD | 0.09 | 0.014 | 1.224 | 18.0 |
| fish StdR | all subsets: 2.7e-16 (E6@530) | brute force: 1.7e-15 rel SD | 0.024 | 0.014 | 1.399 | 11.0 |
| supercond Fast | DP: 2.2e-13 (E10) | single-feature routine, 1 row: abs 1.2e-13 | 8.813 | 0.349 | 1.845 | 248.0 |
| supercond StdR | DP: 5.1e-13 (E8@2048) | single-feature routine, 1 row: abs 1.4e-14 | 170.981 | 4.714 | 2.52 | 2216.0 |
| wine Fast | all subsets: 7.5e-15 (E5@2048) | brute force: 7.8e-15 rel SD | 4.224 | 0.443 | 1.596 | 456.0 |
| wine StdR | all subsets: 6.5e-15 (E4@3799) | brute force: 8.1e-15 rel SD | 12.222 | 0.711 | 2.097 | 1265.0 |

### Table 6. Fidelity with the region constant, and with its mean instead

The six tasks with region members.

| model | rows | Var G / Var s | ≤1 | ≤2 | ≤3 | all orders | region constant only |
|---|---|---|---|---|---|---|---|
| diamonds Fast | 1000 | 0.198 | 0.972 → 0.778 | 0.9993 → 0.8044 | 1.0000 → 0.8022 | 1.0000 → 0.8019 | 0.558 |
| diamonds StdR | 1000 | 0.056 | 0.954 → 0.896 | 0.9959 → 0.9378 | 0.9994 → 0.9414 | 1.0000 → 0.9442 | 0.347 |
| Food Fast | 1000 | 0.000 | 0.115 → 0.115 | 0.9999 → 0.9999 | 1.0000 → 1.0000 | 1.0000 → 1.0000 | -0.617 |
| Food StdR | 1000 | 0.370 | 0.408 → 0.346 | 0.9690 → 0.6083 | 0.9986 → 0.6187 | 1.0000 → 0.6301 | -0.603 |
| houses Fast | 1000 | 0.000 | -0.004 → -0.009 | 0.9875 → 0.9874 | 0.9990 → 0.9986 | 1.0000 → 0.9998 | -0.436 |
| houses StdR | 1000 | 0.209 | 0.622 → 0.452 | 0.9745 → 0.7567 | 0.9994 → 0.7898 | 1.0000 → 0.7911 | -0.344 |
| miami Fast | 1000 | 0.005 | 0.776 → 0.804 | 0.9993 → 0.9948 | 1.0000 → 0.9954 | 1.0000 → 0.9954 | -0.064 |
| miami StdR | 1000 | 0.010 | 0.806 → 0.780 | 0.9912 → 0.9793 | 0.9996 → 0.9891 | 1.0000 → 0.9895 | 0.045 |
| physiochem Fast | 1000 | 0.036 | -1.025 → -1.136 | 0.5283 → 0.5204 | 0.7964 → 0.7580 | 1.0000 → 0.9636 | -1.079 |
| physiochem StdR | 1000 | 0.021 | -0.864 → -0.925 | 0.5032 → 0.4908 | 0.7939 → 0.7640 | 1.0000 → 0.9792 | -0.996 |
| supercond Fast | 600 | 0.010 | 0.888 → 0.876 | 0.9479 → 0.9419 | 0.9746 → 0.9652 | 1.0000 → 0.9899 | -0.873 |
| supercond StdR | 600 | 0.038 | 0.796 → 0.729 | 0.9347 → 0.8726 | 0.9763 → 0.9335 | 1.0000 → 0.9615 | 0.132 |

### Table 7. The exact response along one feature

Structure of the prediction along one feature with the others fixed, at 5 training rows. These are counts of pieces, not
effect sizes.

| model | feature a | jump points per row | knots / rule thr / routing (row 1) | clip kinks | rank-map kinks | factorized kernel terms with a | structure (row 1) |
|---|---|---|---|---|---|---|---|
| airfoil Fast | frequency | 21, 21, 21, 21, 21 | 21 / 0 / 0 | 0, 1, 0, 0, 0 | 21 | 509,936 | piecewise-smooth in frequency with 21 jump points (step-kernel knots 21, rule thresholds 0, routing 0; overlaps merged) and 0 clip kinks -> at most 22 smooth pieces; inside a piece the smooth kernels add 21 rank-map kinks and 0 C2 joins |
| airfoil StdR | frequency | 41, 41, 41, 41, 41 | 21 / 20 / 0 | 0, 1, 0, 0, 0 | 21 | 509,936 | piecewise-smooth in frequency with 41 jump points (step-kernel knots 21, rule thresholds 20, routing 0; overlaps merged) and 0 clip kinks -> at most 42 smooth pieces; inside a piece the smooth kernels add 21 rank-map kinks and 0 C2 joins |
| Fiat Fast | age_in_days | 138, 138, 138, 138, 138 | 138 / 0 / 0 | 0, 0, 0, 0, 0 | 138 | 936,212 | piecewise-smooth in age_in_days with 138 jump points (step-kernel knots 138, rule thresholds 0, routing 0; overlaps merged) and 0 clip kinks -> at most 139 smooth pieces; inside a piece the smooth kernels add 138 rank-map kinks and 0 C2 joins |
| Fiat StdR | age_in_days | 128, 128, 128, 128, 128 | 0 / 128 / 0 | 0, 0, 0, 0, 0 | 0 | 0 | piecewise-smooth in age_in_days with 128 jump points (step-kernel knots 0, rule thresholds 128, routing 0; overlaps merged) and 0 clip kinks -> at most 129 smooth pieces; inside a piece the smooth kernels add 0 rank-map kinks and 0 C2 joins |
| concrete Fast | Cement | 243, 243, 243, 243, 243 | 243 / 0 / 0 | 1, 0, 0, 0, 1 | 243 | 217,876 | piecewise-smooth in Cement with 243 jump points (step-kernel knots 243, rule thresholds 0, routing 0; overlaps merged) and 1 clip kinks -> at most 245 smooth pieces; inside a piece the smooth kernels add 243 rank-map kinks and 243 C2 joins |
| concrete StdR | Cement | 382, 382, 382, 382, 382 | 243 / 139 / 0 | 1, 0, 0, 0, 1 | 243 | 217,876 | piecewise-smooth in Cement with 382 jump points (step-kernel knots 243, rule thresholds 139, routing 0; overlaps merged) and 1 clip kinks -> at most 384 smooth pieces; inside a piece the smooth kernels add 243 rank-map kinks and 243 C2 joins |
| diamonds Fast | carat | 206, 204, 205, 206, 203 | 203 / 0 / 7 | 1, 0, 0, 1, 0 | 1295 | 1,612,621 | piecewise-smooth in carat with 206 jump points (step-kernel knots 203, rule thresholds 0, routing 7; overlaps merged) and 1 clip kinks -> at most 208 smooth pieces; inside a piece the smooth kernels add 1295 rank-map kinks and 150 C2 joins |
| diamonds StdR | carat | 382, 380, 382, 382, 380 | 227 / 153 / 7 | 1, 0, 0, 0, 0 | 1295 | 10,707,286 | piecewise-smooth in carat with 382 jump points (step-kernel knots 227, rule thresholds 153, routing 7; overlaps merged) and 1 clip kinks -> at most 384 smooth pieces; inside a piece the smooth kernels add 1295 rank-map kinks and 0 C2 joins |
| Food Fast | Delivery_location_longitude | 1492, 1492, 1492, 1492, 1492 | 1492 / 0 / 0 | 1, 1, 1, 4, 1 | 8558 | 2,069,187 | piecewise-smooth in Delivery_location_longitude with 1492 jump points (step-kernel knots 1492, rule thresholds 0, routing 0; overlaps merged) and 1 clip kinks -> at most 1494 smooth pieces; inside a piece the smooth kernels add 8558 rank-map kinks and 1492 C2 joins |
| Food StdR | Delivery_location_longitude | 3737, 3737, 3737, 3737, 3737 | 3575 / 162 / 0 | 2, 2, 0, 2, 2 | 0 | 10,375,286 | piecewise-smooth in Delivery_location_longitude with 3737 jump points (step-kernel knots 3575, rule thresholds 162, routing 0; overlaps merged) and 2 clip kinks -> at most 3740 smooth pieces; inside a piece the smooth kernels add 0 rank-map kinks and 0 C2 joins |
| healthcare Fast | smoker (categorical) | - | - | - | - | 527,372 | categorical: 2 levels; one value per level |
| healthcare StdR | smoker (categorical) | - | - | - | - | 527,372 | categorical: 2 levels; one value per level |
| houses Fast | Longitude | 669, 669, 669, 670, 669 | 668 / 0 / 2 | 1, 1, 1, 1, 0 | 2928 | 2,636,654 | piecewise-smooth in Longitude with 669 jump points (step-kernel knots 668, rule thresholds 0, routing 2; overlaps merged) and 1 clip kinks -> at most 671 smooth pieces; inside a piece the smooth kernels add 2928 rank-map kinks and 528 C2 joins |
| houses StdR | Latitude | 931, 931, 931, 931, 931 | 760 / 171 / 3 | 0, 0, 1, 1, 1 | 826 | 2,171,351 | piecewise-smooth in Latitude with 931 jump points (step-kernel knots 760, rule thresholds 171, routing 3; overlaps merged) and 0 clip kinks -> at most 932 smooth pieces; inside a piece the smooth kernels add 826 rank-map kinks and 0 C2 joins |
| miami Fast | LATITUDE | 5245, 5245, 5243, 5244, 5245 | 5243 / 0 / 2 | 0, 1, 0, 0, 0 | 36736 | 529,920 | piecewise-smooth in LATITUDE with 5245 jump points (step-kernel knots 5243, rule thresholds 0, routing 2; overlaps merged) and 0 clip kinks -> at most 5246 smooth pieces; inside a piece the smooth kernels add 36736 rank-map kinks and 2048 C2 joins |
| miami StdR | LATITUDE | 9146, 9146, 9145, 9146, 9146 | 9064 / 81 / 2 | 0, 0, 0, 0, 0 | 18368 | 4,202,496 | piecewise-smooth in LATITUDE with 9146 jump points (step-kernel knots 9064, rule thresholds 81, routing 2; overlaps merged) and 0 clip kinks -> at most 9147 smooth pieces; inside a piece the smooth kernels add 18368 rank-map kinks and 4096 C2 joins |
| physiochem Fast | TotalSurfaceArea | 5, 2, 3, 4, 2 | 0 / 0 / 5 | 0, 0, 2, 3, 1 | 110936 | 6,144 | piecewise-smooth in TotalSurfaceArea with 5 jump points (step-kernel knots 0, rule thresholds 0, routing 5; overlaps merged) and 0 clip kinks -> at most 6 smooth pieces; inside a piece the smooth kernels add 110936 rank-map kinks and 2040 C2 joins |
| physiochem StdR | NonPolarExposedArea | 99, 99, 98, 97, 97 | 0 / 92 / 7 | 2, 0, 1, 0, 0 | 110850 | 8,192 | piecewise-smooth in NonPolarExposedArea with 99 jump points (step-kernel knots 0, rule thresholds 92, routing 7; overlaps merged) and 2 clip kinks -> at most 102 smooth pieces; inside a piece the smooth kernels add 110850 rank-map kinks and 0 C2 joins |
| TID Fast | FCFP6_1024_346 | 2, 2, 2, 2, 2 | 2 / 0 / 0 | 0, 0, 0, 0, 0 | 2 | 238,193 | piecewise-smooth in FCFP6_1024_346 with 2 jump points (step-kernel knots 2, rule thresholds 0, routing 0; overlaps merged) and 0 clip kinks -> at most 3 smooth pieces; inside a piece the smooth kernels add 2 rank-map kinks and 0 C2 joins |
| TID StdR | FCFP6_1024_346 | 3, 3, 3, 3, 3 | 2 / 1 / 0 | 0, 0, 0, 0, 0 | 2 | 2,812,567 | piecewise-smooth in FCFP6_1024_346 with 3 jump points (step-kernel knots 2, rule thresholds 1, routing 0; overlaps merged) and 0 clip kinks -> at most 4 smooth pieces; inside a piece the smooth kernels add 2 rank-map kinks and 0 C2 joins |
| fish Fast | SM1_Dz(Z) | 144, 144, 144, 144, 144 | 144 / 0 / 0 | 0, 0, 0, 0, 0 | 288 | 137,476 | piecewise-smooth in SM1_Dz(Z) with 144 jump points (step-kernel knots 144, rule thresholds 0, routing 0; overlaps merged) and 0 clip kinks -> at most 145 smooth pieces; inside a piece the smooth kernels add 288 rank-map kinks and 144 C2 joins |
| fish StdR | SM1_Dz(Z) | 118, 118, 118, 118, 118 | 0 / 118 / 0 | 0, 0, 0, 0, 0 | 288 | 1,060 | piecewise-smooth in SM1_Dz(Z) with 118 jump points (step-kernel knots 0, rule thresholds 118, routing 0; overlaps merged) and 0 clip kinks -> at most 119 smooth pieces; inside a piece the smooth kernels add 288 rank-map kinks and 144 C2 joins |
| supercond Fast | wtd_mean_fie | 5589, 5589, 5589, 5589, 5588 | 5588 / 0 / 2 | 2, 6, 3, 3, 1 | 42517 | 1,577,482 | piecewise-smooth in wtd_mean_fie with 5589 jump points (step-kernel knots 5588, rule thresholds 0, routing 2; overlaps merged) and 2 clip kinks -> at most 5592 smooth pieces; inside a piece the smooth kernels add 42517 rank-map kinks and 0 C2 joins |
| supercond StdR | mean_Valence | 70, 70, 70, 70, 69 | 61 / 8 / 2 | 0, 0, 0, 0, 1 | 256 | 11,004,400 | piecewise-smooth in mean_Valence with 70 jump points (step-kernel knots 61, rule thresholds 8, routing 2; overlaps merged) and 0 clip kinks -> at most 71 smooth pieces; inside a piece the smooth kernels add 256 rank-map kinks and 0 C2 joins |
| wine Fast | density | 687, 687, 687, 687, 687 | 687 / 0 / 0 | 0, 0, 0, 0, 0 | 899 | 4,209,794 | piecewise-smooth in density with 687 jump points (step-kernel knots 687, rule thresholds 0, routing 0; overlaps merged) and 0 clip kinks -> at most 688 smooth pieces; inside a piece the smooth kernels add 899 rank-map kinks and 0 C2 joins |
| wine StdR | density | 1011, 1011, 1011, 1011, 1011 | 899 / 112 / 0 | 0, 0, 0, 0, 0 | 899 | 7,243,261 | piecewise-smooth in density with 1011 jump points (step-kernel knots 899, rule thresholds 112, routing 0; overlaps merged) and 0 clip kinks -> at most 1012 smooth pieces; inside a piece the smooth kernels add 899 rank-map kinks and 0 C2 joins |

### Table 8. Shared regions

E8 and E9 use one set of regions, and E10 and E11 use one set. The check compares the active region on every row.

| model | pair | stack weights | same state, train rows | same state, μ rows | μ mass outside every box |
|---|---|---|---|---|---|
| diamonds Fast | E8@1024 vs E9@1024 | 0.2108 / 0.1511 | 35960/35960 | 20000/20000 | 0.209 |
| diamonds Fast | E10 vs E11 | 0.0000 / 0.6070 | 35960/35960 | 20000/20000 | 0.000 |
| diamonds StdR | E8@2048 vs E9@2048 | 0.0743 / 0.0313 | 35960/35960 | 20000/20000 | 0.209 |
| diamonds StdR | E10 vs E11 | 0.0000 / 0.3539 | 35960/35960 | 20000/20000 | 0.000 |
| Food StdR | E10 vs E11 | 0.2523 / 0.0000 | 30300/30300 | 20000/20000 | 0.000 |
| houses Fast | E8@1024 vs E9@2048 | 0.3040 / 0.2052 | 13760/13760 | 20000/20000 | 0.411 |
| houses StdR | E8@2048 vs E9@2048 | 0.0000 / 0.0000 | 13760/13760 | 20000/20000 | 0.411 |
| houses StdR | E10 vs E11 | 0.3086 / 0.1339 | 13760/13760 | 20000/20000 | 0.000 |
| miami Fast | E8@1024 vs E9@1024 | 0.3786 / 0.0003 | 9184/9184 | 20000/20000 | 0.536 |
| miami StdR | E8@2048 vs E9@2048 | 0.0251 / 0.0000 | 9184/9184 | 20000/20000 | 0.536 |
| miami StdR | E10 vs E11 | 0.1318 / 0.0829 | 9184/9184 | 20000/20000 | 0.000 |
| physiochem Fast | E8@1024 vs E9@2048 | 0.0000 / 0.7377 | 30486/30486 | 20000/20000 | 0.536 |
| physiochem StdR | E8@2048 vs E9@2048 | 0.0000 / 0.4623 | 30486/30486 | 20000/20000 | 0.536 |
| physiochem StdR | E10 vs E11 | 0.0000 / 0.2178 | 30486/30486 | 20000/20000 | 0.000 |
| supercond Fast | E8@1024 vs E9@1024 | 0.3392 / 0.4367 | 14175/14175 | 20000/20000 | 0.904 |
| supercond Fast | E10 vs E11 | 0.0869 / 0.0446 | 14175/14175 | 20000/20000 | 0.000 |
| supercond StdR | E8@2048 vs E9@2048 | 0.1126 / 0.3741 | 14175/14175 | 20000/20000 | 0.904 |
| supercond StdR | E10 vs E11 | 0.0000 / 0.0000 | 14175/14175 | 20000/20000 | 0.000 |

Numbers stored per member (table 2) are in [`../results/complexity_members.md`](../results/complexity_members.md).
