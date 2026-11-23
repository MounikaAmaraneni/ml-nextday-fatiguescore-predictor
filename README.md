#Implement Linear regression using 3 input paramters that have strong correlation to our target next day fatigue score.
# Input features         |   Correlation
#-----------------------------------------------------------------
# 1.Total Sleep hours    |       -0.879 strong negative corelation
# 2.Sleep Latency        |       +0.711 strong positive corelation
# 3.Bedtime phone minutes|       +0.745 strong negative corelation
#Implement DT using 2 additional features (Caffeine_intake , Deep sleep percentage) along with above features(LR)
#Implement RF using 3 additional features(rem sleep %",physical activity min,screen brightness %) along with above features(LR+DT)
#Implement XGboost using 2 additional features(Age, bluelight filter active) along with above features(LR+DT+RF)
