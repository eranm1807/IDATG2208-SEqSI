Runs: 118 | GPU: Tesla T4 | total training time: 5.78 h

## cifar10 / bn-scale
- Standard: n=3, params=1,148,874, clean_acc=0.8974±0.0030, affine_pure_worst=0.1400±0.0842, affine_clip_mean=0.6386±0.0242, affine_clip_worst=0.1197±0.0306, corr_mean=0.7079±0.0111, spatial_worst=0.7243±0.0608, clean_ece=0.0300±0.0029, pure_conf_range=0.5502±0.1190, pure_conf_norm_range=0.2286±0.1125, inv_err=3.2e+00, inv_agree=0.6357±0.1007
- SEqSI: n=3, params=1,147,968, clean_acc=0.8976±0.0030, affine_pure_worst=0.8976±0.0030, affine_clip_mean=0.7464±0.0107, affine_clip_worst=0.1799±0.0108, corr_mean=0.6950±0.0225, spatial_worst=0.7314±0.0623, clean_ece=0.0355±0.0020, pure_conf_range=0.6435±0.0013, pure_conf_norm_range=0.0000±0.0000, inv_err=1.2e-14, inv_agree=1.0000±0.0000

## cifar10 / bn-standard
- Standard: n=3, params=1,149,770, clean_acc=0.9092±0.0033, affine_pure_worst=0.1753±0.0561, affine_clip_mean=0.6490±0.0118, affine_clip_worst=0.1446±0.0406, corr_mean=0.6709±0.0243, spatial_worst=0.7407±0.0766, clean_ece=0.0409±0.0056, pure_conf_range=0.5388±0.1182, pure_conf_norm_range=0.3661±0.0301, inv_err=2.7e+00, inv_agree=0.5750±0.1001
- SEqSI: n=3, params=1,148,864, clean_acc=0.9104±0.0036, affine_pure_worst=0.2129±0.0167, affine_clip_mean=0.6842±0.0119, affine_clip_worst=0.1645±0.0124, corr_mean=0.6637±0.0079, spatial_worst=0.7399±0.0908, clean_ece=0.0417±0.0028, pure_conf_range=0.5091±0.0737, pure_conf_norm_range=0.2253±0.1863, inv_err=3.0e+00, inv_agree=0.8913±0.0127

## cifar10 / depth1
- Standard: n=3, params=373,386, clean_acc=0.8230±0.0055, affine_pure_worst=0.1547±0.0343, affine_clip_mean=0.5505±0.0087, affine_clip_worst=0.1069±0.0136, corr_mean=0.6708±0.0175, spatial_worst=0.5052±0.1023, clean_ece=0.0173±0.0042, pure_conf_range=0.5267±0.0308, pure_conf_norm_range=0.2825±0.0399, inv_err=8.7e+00, inv_agree=0.5263±0.0143
- SEqSI: n=3, params=372,928, clean_acc=0.8322±0.0021, affine_pure_worst=0.8322±0.0021, affine_clip_mean=0.6847±0.0019, affine_clip_worst=0.1647±0.0135, corr_mean=0.6763±0.0094, spatial_worst=0.5952±0.0275, clean_ece=0.0210±0.0050, pure_conf_range=0.7299±0.0030, pure_conf_norm_range=0.0000±0.0000, inv_err=9.8e-15, inv_agree=1.0000±0.0000

## cifar10 / depth3
- Standard: n=3, params=1,922,570, clean_acc=0.9003±0.0025, affine_pure_worst=0.1760±0.0329, affine_clip_mean=0.6643±0.0109, affine_clip_worst=0.1486±0.0306, corr_mean=0.7272±0.0242, spatial_worst=0.7999±0.0162, clean_ece=0.0605±0.0025, pure_conf_range=0.4639±0.1288, pure_conf_norm_range=0.3131±0.1515, inv_err=2.9e+00, inv_agree=0.6977±0.0680
- SEqSI: n=3, params=1,921,216, clean_acc=0.9004±0.0068, affine_pure_worst=0.9004±0.0068, affine_clip_mean=0.7610±0.0005, affine_clip_worst=0.2094±0.0153, corr_mean=0.7220±0.0067, spatial_worst=0.7775±0.0567, clean_ece=0.0622±0.0054, pure_conf_range=0.3869±0.0103, pure_conf_norm_range=0.0000±0.0000, inv_err=7.7e-15, inv_agree=1.0000±0.0000

## cifar10 / main
- Standard: n=5, params=1,147,978, clean_acc=0.8925±0.0012, affine_pure_worst=0.1275±0.0402, affine_clip_mean=0.6421±0.0074, affine_clip_worst=0.1370±0.0198, corr_mean=0.7378±0.0053, spatial_worst=0.6862±0.0611, c10c_mean=0.7418±0.0035, clean_ece=0.0638±0.0012, pure_conf_range=0.4841±0.0970, pure_conf_norm_range=0.2447±0.1884, inv_err=1.2e+01, inv_agree=0.6374±0.0248
- SEqSI: n=5, params=1,147,072, clean_acc=0.8924±0.0029, affine_pure_worst=0.8924±0.0029, affine_clip_mean=0.7524±0.0030, affine_clip_worst=0.1904±0.0111, corr_mean=0.7176±0.0059, spatial_worst=0.7273±0.0176, c10c_mean=0.7590±0.0052, clean_ece=0.0640±0.0024, pure_conf_range=0.4657±0.0051, pure_conf_norm_range=0.0000±0.0000, inv_err=9.9e-15, inv_agree=1.0000±0.0000
- Standard + aug.: n=5, params=1,147,978, clean_acc=0.8907±0.0018, affine_pure_worst=0.1759±0.0494, affine_clip_mean=0.7833±0.0015, affine_clip_worst=0.3733±0.0081, corr_mean=0.7554±0.0072, spatial_worst=0.3021±0.0844, c10c_mean=0.7789±0.0050, clean_ece=0.0522±0.0024, pure_conf_range=0.3207±0.0214, pure_conf_norm_range=0.1912±0.0341, inv_err=3.4e+01, inv_agree=0.6956±0.0129
- Standard + std.: n=5, params=1,147,978, clean_acc=0.8922±0.0030, affine_pure_worst=0.8922±0.0029, affine_clip_mean=0.7504±0.0021, affine_clip_worst=0.1875±0.0050, corr_mean=0.7328±0.0059, spatial_worst=0.6742±0.0354, c10c_mean=0.7681±0.0027, clean_ece=0.0643±0.0023, pure_conf_range=0.0000±0.0000, pure_conf_norm_range=0.0000±0.0000, inv_err=3.0e+00, inv_agree=1.0000±0.0000
- SEqSI + aug.: n=5, params=1,147,072, clean_acc=0.8944±0.0017, affine_pure_worst=0.8944±0.0017, affine_clip_mean=0.8009±0.0010, affine_clip_worst=0.3309±0.0054, corr_mean=0.7139±0.0090, spatial_worst=0.7373±0.0087, c10c_mean=0.7547±0.0068, clean_ece=0.0517±0.0023, pure_conf_range=0.5120±0.0067, pure_conf_norm_range=0.0000±0.0000, inv_err=1.4e-14, inv_agree=1.0000±0.0000
- SEq: n=5, params=1,147,072, clean_acc=0.8913±0.0019, affine_pure_worst=0.1468±0.0481, affine_clip_mean=0.6610±0.0038, affine_clip_worst=0.1559±0.0049, corr_mean=0.7412±0.0059, spatial_worst=0.6989±0.0397, c10c_mean=0.7474±0.0041, clean_ece=0.0631±0.0023, pure_conf_range=0.6108±0.0504, pure_conf_norm_range=0.2600±0.0564, inv_err=1.2e+01, inv_agree=0.6686±0.0297
- SI: n=5, params=1,147,914, clean_acc=0.8951±0.0024, affine_pure_worst=0.1949±0.0291, affine_clip_mean=0.6931±0.0045, affine_clip_worst=0.1790±0.0170, corr_mean=0.7132±0.0102, spatial_worst=0.7636±0.0095, c10c_mean=0.7291±0.0063, clean_ece=0.0628±0.0013, pure_conf_range=0.4724±0.0834, pure_conf_norm_range=0.2063±0.0659, inv_err=3.0e+00, inv_agree=0.9134±0.0075

## fashionmnist / bn-scale
- Standard: n=3, params=1,147,722, clean_acc=0.9408±0.0063, affine_pure_worst=0.2188±0.0924, affine_clip_mean=0.6658±0.0099, affine_clip_worst=0.2132±0.0682, corr_mean=0.8716±0.0130, spatial_worst=0.5275±0.1506, clean_ece=0.0322±0.0096, pure_conf_range=0.2533±0.1158, pure_conf_norm_range=0.2678±0.1455, inv_err=1.6e+01, inv_agree=0.6057±0.0488
- SEqSI: n=3, params=1,146,816, clean_acc=0.9367±0.0029, affine_pure_worst=0.9367±0.0029, affine_clip_mean=0.8623±0.0034, affine_clip_worst=0.4807±0.0136, corr_mean=0.8847±0.0077, spatial_worst=0.8609±0.0596, clean_ece=0.0380±0.0028, pure_conf_range=0.5119±0.0149, pure_conf_norm_range=0.0000±0.0000, inv_err=8.5e-15, inv_agree=1.0000±0.0000

## fashionmnist / bn-standard
- Standard: n=3, params=1,148,618, clean_acc=0.9421±0.0037, affine_pure_worst=0.1399±0.0572, affine_clip_mean=0.6633±0.0230, affine_clip_worst=0.1399±0.0572, corr_mean=0.8666±0.0008, spatial_worst=0.2301±0.2439, clean_ece=0.0358±0.0045, pure_conf_range=0.1887±0.0934, pure_conf_norm_range=0.1074±0.4583, inv_err=4.2e+01, inv_agree=0.4740±0.1209
- SEqSI: n=3, params=1,147,712, clean_acc=0.9412±0.0037, affine_pure_worst=0.6637±0.0496, affine_clip_mean=0.8318±0.0025, affine_clip_worst=0.3906±0.0267, corr_mean=0.8565±0.0086, spatial_worst=0.6434±0.1094, clean_ece=0.0391±0.0034, pure_conf_range=0.0887±0.0162, pure_conf_norm_range=0.1288±0.0115, inv_err=3.8e+00, inv_agree=0.9183±0.0174

## fashionmnist / depth1
- Standard: n=3, params=372,234, clean_acc=0.9295±0.0016, affine_pure_worst=0.1084±0.0351, affine_clip_mean=0.5808±0.0164, affine_clip_worst=0.1154±0.0654, corr_mean=0.8673±0.0059, spatial_worst=0.3163±0.0808, clean_ece=0.0152±0.0006, pure_conf_range=0.2111±0.0357, pure_conf_norm_range=0.1120±0.2342, inv_err=6.9e+01, inv_agree=0.4120±0.0329
- SEqSI: n=3, params=371,776, clean_acc=0.9289±0.0039, affine_pure_worst=0.9289±0.0039, affine_clip_mean=0.8550±0.0077, affine_clip_worst=0.4373±0.0212, corr_mean=0.8735±0.0176, spatial_worst=0.7755±0.0310, clean_ece=0.0204±0.0051, pure_conf_range=0.5946±0.0129, pure_conf_norm_range=0.0000±0.0000, inv_err=9.2e-15, inv_agree=1.0000±0.0000

## fashionmnist / depth3
- Standard: n=3, params=1,921,418, clean_acc=0.9413±0.0011, affine_pure_worst=0.1305±0.0473, affine_clip_mean=0.6388±0.0351, affine_clip_worst=0.1305±0.0473, corr_mean=0.8577±0.0069, spatial_worst=0.6279±0.1703, clean_ece=0.0433±0.0013, pure_conf_range=0.1648±0.1319, pure_conf_norm_range=0.1746±0.0624, inv_err=7.1e+00, inv_agree=0.6383±0.0650
- SEqSI: n=3, params=1,920,064, clean_acc=0.9375±0.0027, affine_pure_worst=0.9375±0.0027, affine_clip_mean=0.8641±0.0043, affine_clip_worst=0.4967±0.0089, corr_mean=0.8779±0.0131, spatial_worst=0.8995±0.0255, clean_ece=0.0469±0.0027, pure_conf_range=0.2247±0.0080, pure_conf_norm_range=0.0000±0.0000, inv_err=1.6e-14, inv_agree=1.0000±0.0000

## fashionmnist / main
- Standard: n=5, params=1,146,826, clean_acc=0.9407±0.0013, affine_pure_worst=0.1545±0.0287, affine_clip_mean=0.6463±0.0287, affine_clip_worst=0.1545±0.0287, corr_mean=0.8672±0.0042, spatial_worst=0.5733±0.0539, clean_ece=0.0417±0.0011, pure_conf_range=0.1906±0.0949, pure_conf_norm_range=0.1868±0.0493, inv_err=1.1e+01, inv_agree=0.6004±0.0345
- SEqSI: n=5, params=1,145,920, clean_acc=0.9372±0.0011, affine_pure_worst=0.9372±0.0011, affine_clip_mean=0.8647±0.0016, affine_clip_worst=0.4984±0.0148, corr_mean=0.8907±0.0047, spatial_worst=0.8854±0.0165, clean_ece=0.0451±0.0014, pure_conf_range=0.2808±0.0055, pure_conf_norm_range=0.0000±0.0000, inv_err=1.7e-14, inv_agree=1.0000±0.0000
- Standard + aug.: n=5, params=1,146,826, clean_acc=0.9383±0.0026, affine_pure_worst=0.5220±0.1839, affine_clip_mean=0.9065±0.0013, affine_clip_worst=0.7026±0.0015, corr_mean=0.8744±0.0065, spatial_worst=0.4517±0.0971, clean_ece=0.0336±0.0024, pure_conf_range=0.0790±0.0063, pure_conf_norm_range=0.1353±0.0518, inv_err=1.8e+01, inv_agree=0.7976±0.0477
- Standard + std.: n=5, params=1,146,826, clean_acc=0.9383±0.0021, affine_pure_worst=0.9383±0.0021, affine_clip_mean=0.8641±0.0025, affine_clip_worst=0.4744±0.0202, corr_mean=0.8908±0.0102, spatial_worst=0.7223±0.0415, clean_ece=0.0434±0.0021, pure_conf_range=0.0000±0.0000, pure_conf_norm_range=0.0000±0.0000, inv_err=3.0e+00, inv_agree=1.0000±0.0000
- SEqSI + aug.: n=5, params=1,145,920, clean_acc=0.9371±0.0010, affine_pure_worst=0.9371±0.0010, affine_clip_mean=0.9041±0.0008, affine_clip_worst=0.6691±0.0042, corr_mean=0.8901±0.0077, spatial_worst=0.8999±0.0114, clean_ece=0.0396±0.0014, pure_conf_range=0.2930±0.0039, pure_conf_norm_range=0.0000±0.0000, inv_err=8.1e-15, inv_agree=1.0000±0.0000
- SEq: n=5, params=1,145,920, clean_acc=0.9392±0.0014, affine_pure_worst=0.1785±0.1003, affine_clip_mean=0.7031±0.0174, affine_clip_worst=0.2565±0.0371, corr_mean=0.8890±0.0027, spatial_worst=0.2387±0.1505, clean_ece=0.0430±0.0024, pure_conf_range=0.3511±0.0490, pure_conf_norm_range=0.2280±0.0868, inv_err=9.7e+01, inv_agree=0.5194±0.0509
- SI: n=5, params=1,146,762, clean_acc=0.9378±0.0022, affine_pure_worst=0.7568±0.0166, affine_clip_mean=0.8367±0.0033, affine_clip_worst=0.4069±0.0242, corr_mean=0.8806±0.0040, spatial_worst=0.8755±0.0221, clean_ece=0.0452±0.0020, pure_conf_range=0.1349±0.0321, pure_conf_norm_range=0.0848±0.0180, inv_err=2.5e+00, inv_agree=0.9628±0.0056

## Significance (A - B, percentage points)
- cifar10 SEqSI vs Standard [Clean]: -0.02±0.35 pp, p=0.9060, p_holm=1.0000, wilcoxon=0.8125
- cifar10 SEqSI vs Standard [Clipped affine]: +11.03±0.71 pp, p=0.0000, p_holm=0.0000, wilcoxon=0.0625
- cifar10 SEqSI vs Standard [Corruptions]: -2.03±0.56 pp, p=0.0006, p_holm=0.0133, wilcoxon=0.0625
- cifar10 SEqSI vs Standard [Spatial shift]: +1.04±1.35 pp, p=0.0988, p_holm=1.0000, wilcoxon=0.1250
- cifar10 SEqSI vs Standard [CIFAR-10-C]: +1.73±0.58 pp, p=0.0012, p_holm=0.0235, wilcoxon=0.0625
- cifar10 Standard + aug. vs SEqSI [Clean]: -0.17±0.46 pp, p=0.3535, p_holm=1.0000, wilcoxon=0.4375
- cifar10 Standard + aug. vs SEqSI [Clipped affine]: +3.09±0.25 pp, p=0.0000, p_holm=0.0001, wilcoxon=0.0625
- cifar10 Standard + aug. vs SEqSI [Corruptions]: +3.78±0.78 pp, p=0.0002, p_holm=0.0045, wilcoxon=0.0625
- cifar10 Standard + aug. vs SEqSI [Spatial shift]: -14.27±4.40 pp, p=0.0008, p_holm=0.0193, wilcoxon=0.0625
- cifar10 Standard + aug. vs SEqSI [CIFAR-10-C]: +1.99±0.66 pp, p=0.0011, p_holm=0.0235, wilcoxon=0.0625
- cifar10 Standard + std. vs SEqSI [Clean]: -0.02±0.36 pp, p=0.8958, p_holm=1.0000, wilcoxon=1.0000
- cifar10 Standard + std. vs SEqSI [Clipped affine]: -0.20±0.29 pp, p=0.1292, p_holm=1.0000, wilcoxon=0.0625
- cifar10 Standard + std. vs SEqSI [Corruptions]: +1.52±0.48 pp, p=0.0009, p_holm=0.0207, wilcoxon=0.0625
- cifar10 Standard + std. vs SEqSI [Spatial shift]: -1.47±1.16 pp, p=0.0248, p_holm=0.3466, wilcoxon=0.0625
- cifar10 Standard + std. vs SEqSI [CIFAR-10-C]: +0.91±0.34 pp, p=0.0018, p_holm=0.0329, wilcoxon=0.0625
- cifar10 SEqSI + aug. vs SEqSI [Clean]: +0.20±0.45 pp, p=0.2784, p_holm=1.0000, wilcoxon=0.3125
- cifar10 SEqSI + aug. vs SEqSI [Clipped affine]: +4.85±0.24 pp, p=0.0000, p_holm=0.0000, wilcoxon=0.0625
- cifar10 SEqSI + aug. vs SEqSI [Corruptions]: -0.37±0.75 pp, p=0.2429, p_holm=1.0000, wilcoxon=0.3125
- cifar10 SEqSI + aug. vs SEqSI [Spatial shift]: +0.29±0.39 pp, p=0.1094, p_holm=1.0000, wilcoxon=0.3125
- cifar10 SEqSI + aug. vs SEqSI [CIFAR-10-C]: -0.43±0.59 pp, p=0.1106, p_holm=1.0000, wilcoxon=0.1875
- cifar10 SEq vs SEqSI [Clean]: -0.11±0.35 pp, p=0.4336, p_holm=1.0000, wilcoxon=0.6250
- cifar10 SEq vs SEqSI [Clipped affine]: -9.14±0.48 pp, p=0.0000, p_holm=0.0000, wilcoxon=0.0625
- cifar10 SEq vs SEqSI [Corruptions]: +2.36±0.92 pp, p=0.0021, p_holm=0.0349, wilcoxon=0.0625
- cifar10 SEq vs SEqSI [Spatial shift]: -0.83±1.27 pp, p=0.1457, p_holm=1.0000, wilcoxon=0.1875
- cifar10 SEq vs SEqSI [CIFAR-10-C]: -1.16±0.68 pp, p=0.0088, p_holm=0.1326, wilcoxon=0.0625
- cifar10 SI vs SEqSI [Clean]: +0.27±0.42 pp, p=0.1537, p_holm=1.0000, wilcoxon=0.0625
- cifar10 SI vs SEqSI [Clipped affine]: -5.93±0.42 pp, p=0.0000, p_holm=0.0001, wilcoxon=0.0625
- cifar10 SI vs SEqSI [Corruptions]: -0.44±1.47 pp, p=0.4539, p_holm=1.0000, wilcoxon=0.4375
- cifar10 SI vs SEqSI [Spatial shift]: +0.94±0.51 pp, p=0.0068, p_holm=0.1091, wilcoxon=0.0625
- cifar10 SI vs SEqSI [CIFAR-10-C]: -3.00±1.07 pp, p=0.0015, p_holm=0.0277, wilcoxon=0.0625
- fashionmnist SEqSI vs Standard [Clean]: -0.35±0.20 pp, p=0.0087, p_holm=0.1127, wilcoxon=0.0625
- fashionmnist SEqSI vs Standard [Clipped affine]: +21.84±2.88 pp, p=0.0000, p_holm=0.0006, wilcoxon=0.0625
- fashionmnist SEqSI vs Standard [Corruptions]: +2.34±0.71 pp, p=0.0008, p_holm=0.0115, wilcoxon=0.0625
- fashionmnist SEqSI vs Standard [Spatial shift]: +13.17±2.51 pp, p=0.0001, p_holm=0.0024, wilcoxon=0.0625
- fashionmnist Standard + aug. vs SEqSI [Clean]: +0.11±0.17 pp, p=0.1672, p_holm=1.0000, wilcoxon=0.1875
- fashionmnist Standard + aug. vs SEqSI [Clipped affine]: +4.18±0.19 pp, p=0.0000, p_holm=0.0000, wilcoxon=0.0625
- fashionmnist Standard + aug. vs SEqSI [Corruptions]: -1.62±0.38 pp, p=0.0003, p_holm=0.0053, wilcoxon=0.0625
- fashionmnist Standard + aug. vs SEqSI [Spatial shift]: -17.91±5.18 pp, p=0.0007, p_holm=0.0106, wilcoxon=0.0625
- fashionmnist Standard + std. vs SEqSI [Clean]: +0.11±0.17 pp, p=0.1510, p_holm=1.0000, wilcoxon=0.1250
- fashionmnist Standard + std. vs SEqSI [Clipped affine]: -0.06±0.29 pp, p=0.6171, p_holm=1.0000, wilcoxon=0.8125
- fashionmnist Standard + std. vs SEqSI [Corruptions]: +0.01±0.80 pp, p=0.9741, p_holm=1.0000, wilcoxon=1.0000
- fashionmnist Standard + std. vs SEqSI [Spatial shift]: -5.12±1.36 pp, p=0.0005, p_holm=0.0082, wilcoxon=0.0625
- fashionmnist SEqSI + aug. vs SEqSI [Clean]: -0.01±0.14 pp, p=0.8544, p_holm=1.0000, wilcoxon=0.8750
- fashionmnist SEqSI + aug. vs SEqSI [Clipped affine]: +3.94±0.21 pp, p=0.0000, p_holm=0.0000, wilcoxon=0.0625
- fashionmnist SEqSI + aug. vs SEqSI [Corruptions]: -0.06±1.01 pp, p=0.8817, p_holm=1.0000, wilcoxon=1.0000
- fashionmnist SEqSI + aug. vs SEqSI [Spatial shift]: +0.49±0.49 pp, p=0.0502, p_holm=0.5518, wilcoxon=0.1250
- fashionmnist SEq vs SEqSI [Clean]: +0.20±0.22 pp, p=0.0669, p_holm=0.6693, wilcoxon=0.0625
- fashionmnist SEq vs SEqSI [Clipped affine]: -16.16±1.71 pp, p=0.0000, p_holm=0.0003, wilcoxon=0.0625
- fashionmnist SEq vs SEqSI [Corruptions]: -0.17±0.53 pp, p=0.4251, p_holm=1.0000, wilcoxon=0.6250
- fashionmnist SEq vs SEqSI [Spatial shift]: -34.76±13.68 pp, p=0.0021, p_holm=0.0298, wilcoxon=0.0625
- fashionmnist SI vs SEqSI [Clean]: +0.06±0.26 pp, p=0.5593, p_holm=1.0000, wilcoxon=0.6250
- fashionmnist SI vs SEqSI [Clipped affine]: -2.80±0.35 pp, p=0.0000, p_holm=0.0005, wilcoxon=0.0625
- fashionmnist SI vs SEqSI [Corruptions]: -1.01±0.83 pp, p=0.0285, p_holm=0.3418, wilcoxon=0.0625
- fashionmnist SI vs SEqSI [Spatial shift]: -0.58±0.96 pp, p=0.1654, p_holm=1.0000, wilcoxon=0.3125
