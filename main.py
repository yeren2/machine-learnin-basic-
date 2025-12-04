from sklearn.tree import DecisionTreeRegressor
import pandas as pd

data = {'arac_yasi': [5, 2, 8, 1],
        'motor_gucu': [120, 90, 150, 75],
        'servis_sikligi': [3, 1, 5, 0],
        'toplam_kilometre': [85000, 30000, 150000, 15000]}

data_ek = {
    'arac_yasi': [10, 3, 6],
    'motor_gucu': [160, 100, 135],
    'servis_sikligi': [6, 2, 4],
    'toplam_kilometre': [200000, 45000, 110000]
}

data_new=pd.DataFrame(data)
dt_ek=pd.DataFrame(data_ek)

data_all=pd.concat([data_new,dt_ek],ignore_index=True)
print(data_all)

arac_x=data_new[['arac_yasi',"motor_gucu","servis_sikligi"]]
arac_y=data_new["toplam_kilometre"]

arac_model=DecisionTreeRegressor(random_state=42,min_samples_leaf=1)
arac_model.fit(arac_x,arac_y)
print(arac_model.predict(X=arac_x))
