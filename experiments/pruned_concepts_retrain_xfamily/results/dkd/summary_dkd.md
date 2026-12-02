# Train-split d_k over K (robust = dkd / dknd arms), aggregate_dkd.py


## cub DCBM (K_full 1024, deployed 75.75 / 35.10, robust arm dkd)

dataset model   K  share  n_seeds  clean  corr  d_clean  d_corr  rand_clean  rand_corr  rob_minus_rand  test_corr  test_minus_rob
    cub  DCBM 128   0.12        3   0.73  0.44    -3.09    9.00        0.72       0.31           12.97       0.44            0.16
    cub  DCBM 256   0.25        3   0.75  0.45    -0.54    9.53        0.75       0.33           11.24       0.44           -0.53
    cub  DCBM 384   0.38        3   0.76  0.44    -0.17    8.55        0.75       0.35            9.07       0.44           -0.09
    cub  DCBM 512   0.50        3   0.76  0.43    -0.21    7.42        0.75       0.35            7.69       0.42           -0.12
    cub  DCBM 640   0.62        3   0.76  0.41    -0.06    6.09        0.76       0.35            6.19       0.41           -0.44
    cub  DCBM 768   0.75        3   0.76  0.40    -0.16    4.55        0.75       0.35            4.44       0.40           -0.12
    cub  DCBM 896   0.88        3   0.76  0.38     0.02    3.33        0.76       0.35            3.35       0.38           -0.18

plateau [128, 256, 384, 512, 640, 768, 896]  K_min 128  K* 256  missing sizes []


## cub LF-CBM (K_full 329, deployed 75.13 / 39.65, robust arm dkd)

dataset  model   K  share  n_seeds  clean  corr  d_clean  d_corr  rand_clean  rand_corr  rob_minus_rand  test_corr  test_minus_rob
    cub LF-CBM  41   0.12        3   0.67  0.36    -8.34   -3.59        0.66       0.27            8.83       0.36           -0.09
    cub LF-CBM  82   0.25        3   0.71  0.40    -3.99    0.68        0.72       0.34            6.09       0.40            0.00
    cub LF-CBM 123   0.37        3   0.74  0.43    -1.26    2.97        0.73       0.37            5.53       0.43           -0.00
    cub LF-CBM 164   0.50        3   0.75  0.43    -0.42    2.99        0.74       0.38            4.88       0.43           -0.05
    cub LF-CBM 206   0.63        3   0.75  0.43    -0.42    3.18        0.75       0.38            4.34       0.43            0.16
    cub LF-CBM 247   0.75        3   0.75  0.42    -0.40    2.54        0.75       0.39            3.37       0.42            0.14
    cub LF-CBM 288   0.88        3   0.75  0.42    -0.05    2.31        0.75       0.39            2.89       0.42           -0.07

plateau [82, 123, 164, 206, 247, 288]  K_min 82  K* 206  missing sizes []


## cub PCBM (K_full 112, deployed 77.67 / 50.80, robust arm dknd)

dataset model  K  share  n_seeds  clean  corr  d_clean  d_corr  rand_clean  rand_corr  rob_minus_rand  test_corr  test_minus_rob
    cub  PCBM 14   0.12        3   0.35  0.22   -42.69  -28.57        0.40       0.20            2.01       0.22           -0.51
    cub  PCBM 28   0.25        3   0.59  0.38   -19.05  -12.65        0.62       0.33            5.17       0.40            1.64
    cub  PCBM 42   0.38        3   0.68  0.46    -9.39   -4.91        0.70       0.40            6.27       0.45           -0.54
    cub  PCBM 56   0.50        3   0.73  0.50    -5.13   -1.24        0.73       0.45            4.35       0.49           -0.09
    cub  PCBM 70   0.62        3   0.75  0.51    -2.57    0.22        0.75       0.47            4.24       0.52            0.51
    cub  PCBM 84   0.75        3   0.76  0.53    -1.63    1.79        0.76       0.49            3.92       0.53           -0.05
    cub  PCBM 98   0.88        3   0.77  0.52    -1.01    1.40        0.77       0.50            2.49       0.52            0.00

plateau [70, 84, 98]  K_min 70  K* 84  missing sizes []


## imagenet DCBM (K_full 2048, deployed 69.77 / 45.13, robust arm dkd)

 dataset model    K  share  n_seeds  clean  corr  d_clean  d_corr  rand_clean  rand_corr  rob_minus_rand  test_corr  test_minus_rob
imagenet  DCBM  200   0.10        3   0.65  0.41    -4.73   -4.09        0.64       0.36            4.74       0.41           -0.32
imagenet  DCBM  400   0.20        3   0.67  0.44    -2.48   -0.91        0.67       0.40            4.25       0.44            0.13
imagenet  DCBM  800   0.39        1   0.69  0.46    -1.12    0.75        0.68       0.43            3.30       0.46            0.10
imagenet  DCBM 1200   0.59        3   0.69  0.46    -0.46    1.30        0.69       0.44            2.64       0.46           -0.34
imagenet  DCBM 1600   0.78        1   0.69  0.46    -0.32    0.89        0.69       0.45            1.18       0.46           -0.02

plateau [800, 1200, 1600]  K_min 800  K* 1200  missing sizes []


## imagenet LF-CBM (K_full 4589, deployed 75.48 / 53.20, robust arm dkd)

 dataset  model    K  share  n_seeds  clean  corr  d_clean  d_corr  rand_clean  rand_corr  rob_minus_rand  test_corr  test_minus_rob
imagenet LF-CBM  400   0.09        3   0.72  0.51    -3.80   -2.54        0.72       0.48            3.08       0.50           -0.53
imagenet LF-CBM  800   0.17        3   0.73  0.52    -2.40   -0.80        0.74       0.50            2.60       0.52           -0.19
imagenet LF-CBM 1200   0.26        1   0.74  0.53    -1.69    0.10        0.74       0.51            2.55       0.53           -0.26
imagenet LF-CBM 1600   0.35        1   0.74  0.54    -1.31    0.41        0.74       0.51            2.18       0.54           -0.00
imagenet LF-CBM 2000   0.44        1   0.75  0.54    -0.92    0.72        0.75       0.52            2.17       0.54            0.12
imagenet LF-CBM 2400   0.52        1   0.75  0.54    -0.57    0.89        0.75       0.52            1.97       0.54           -0.02
imagenet LF-CBM 2800   0.61        1   0.75  0.54    -0.48    1.07        0.75       0.52            1.86       0.54           -0.02
imagenet LF-CBM 3200   0.70        1   0.75  0.54    -0.35    1.00        0.75       0.53            1.60       0.54            0.03
imagenet LF-CBM 3600   0.78        3   0.75  0.54    -0.24    1.11        0.75       0.53            1.54       0.54            0.02
imagenet LF-CBM 4000   0.87        1   0.75  0.54    -0.17    1.01        0.75       0.53            1.25       0.54            0.01

plateau [1200, 1600, 2000, 2400, 2800, 3200, 3600, 4000]  K_min 1200  K* 3600  missing sizes []


## imagenet PCBM (K_full 4589, deployed 72.12 / 49.72, robust arm dkd)

 dataset model    K  share  n_seeds  clean  corr  d_clean  d_corr  rand_clean  rand_corr  rob_minus_rand  test_corr  test_minus_rob
imagenet  PCBM  400   0.09        1   0.65  0.43    -7.14   -6.53        0.67       0.43            0.54       0.43           -0.01
imagenet  PCBM  800   0.17        3   0.68  0.46    -4.28   -3.89        0.69       0.45            0.43       0.46            0.00
imagenet  PCBM 1200   0.26        1   0.69  0.47    -3.34   -2.48        0.70       0.47            0.65       0.47           -0.23
imagenet  PCBM 1600   0.35        1   0.70  0.48    -2.45   -1.50        0.71       0.47            0.79       0.48           -0.27
imagenet  PCBM 2000   0.44        1   0.70  0.49    -2.02   -0.94        0.71       0.48            0.81       0.49           -0.17
imagenet  PCBM 2400   0.52        1   0.71  0.49    -1.55   -0.38        0.71       0.48            0.88       0.49           -0.17
imagenet  PCBM 2800   0.61        1   0.71  0.50    -1.14   -0.04        0.72       0.49            0.81       0.50           -0.12
imagenet  PCBM 3200   0.70        1   0.71  0.50    -0.85    0.32        0.72       0.49            0.99       0.50           -0.18
imagenet  PCBM 3600   0.78        3   0.72  0.50    -0.53    0.65        0.72       0.49            1.10       0.50           -0.23
imagenet  PCBM 4000   0.87        3   0.72  0.50    -0.37    0.59        0.72       0.49            0.85       0.50           -0.11

plateau [3200, 3600, 4000]  K_min 3200  K* 3600  missing sizes []
