import numpy as np
import matplotlib.pyplot as plt
from Dataset import X_admissions,y_admissions,X_microchips,y_microchips 

np.random.seed(1)
idx = np.random.permutation(200)

x_train, y_train = X_admissions[idx[:160]], y_admissions[idx[:160]]
x_test,  y_test  = X_admissions[idx[160:]], y_admissions[idx[160:]]
#print(x_train.shape,y_train.shape)

def sigmoid(z):
    
    g=1/(1+np.exp(-z))

    return g

def compute_cost(x,y,w,b):
    m=x.shape[0]
    total=0

    for i in range(m):
        
        z=np.dot(w,x[i])+b
        f=sigmoid(z)

        total+=(-y[i]*np.log(f)-(1-y[i])*np.log(1-f))*(1/m)

    return total

def compute_gradient(x,y,w,b):

    m,n=x.shape
    dj_dw=np.zeros(n)
    dj_db=0

    for i in range(m):
        f=sigmoid(np.dot(w,x[i])+b)
        err=f-y[i]

        dj_dw+=(err*x[i])/m
        dj_db+=(err)/m

    return dj_dw,dj_db    

#print(compute_cost(x_train, y_train, np.zeros(2), 0.0))
#print(compute_gradient(x_train, y_train, np.zeros(2), 0.0))

def zscore_normalisation(x):
    mu=np.mean(x, axis=0)
    sigma=np.std(x, axis=0)
    x_scaled=(x-mu)/sigma

    return x_scaled,mu,sigma



x_scaled,mu,sigma=zscore_normalisation(x_train)



# fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# for a, data, title in [(ax[0], x_train, "Raw"), (ax[1], x_scaled, "Scaled")]:
#    a.scatter(data[y_train==1, 0], data[y_train==1, 1], marker='x', c='green', label='admitted')
#    a.scatter(data[y_train==0, 0], data[y_train==0, 1], marker='o', c='red', label='not admitted')
#    a.set_xlabel("exam1")
#    a.set_ylabel("exam2")
#    a.set_title(title)
#    a.legend()

plt.show()

def gradient_descent(x,y,w,b,alpha,iter):
    cost_history=[]

    for i in range(iter):
        dj_dw,dj_db=compute_gradient(x,y,w,b)
        
        temp_w=w
        temp_b=b

        w=temp_w-(alpha*dj_dw)
        b=temp_b-(alpha*dj_db)

        cost_history.append(compute_cost(x,y,w,b))

    return w,b,cost_history    

#print(gradient_descent(x_scaled,y_train,np.zeros(2),0,0.1,1000))

def predict(x,w,b):
    f=sigmoid(np.dot(x,w)+b)
    return (f>=0.5).astype(int)

# plt.scatter(x_scaled[y_train==1, 0], x_scaled[y_train==1, 1], c='green', label='admitted')
# plt.scatter(x_scaled[y_train==0, 0], x_scaled[y_train==0, 1], c='red', label='not admitted')

# x1_line = np.array([-1.7, 1.7])
# x2_line = (-3.45*x1_line + 0.79) / 2.69    # finds the 50/50 spots

# plt.plot(x1_line, x2_line, c='blue', label='50/50 line')
# plt.ylim(-2, 2)
# plt.legend()
# plt.show()
def admission_chance(exam1, exam2):
    x = np.array([exam1, exam2])
    x = (x-mu)/sigma
    w,b,cost_history=gradient_descent(x_scaled,y_train,np.zeros(2),0,0.1,1000)
    chance=sigmoid(w[0]*x[0]+w[1]*x[1]+b)
    return chance

print("-------------------------------------(.)-------------------------------------")
print()
print("~~THIS MODEL PREDICTS YOUR CHANCE OF UNIVERSITY ADMISSION~~")
print()

exam1 = float(input("ENTER YOUR EXAM 1 SCORE (0-100): "))
exam2 = float(input("ENTER YOUR EXAM 2 SCORE (0-100): "))
print()

chance = admission_chance(exam1, exam2)
print(f"YOUR CHANCE OF ADMISSION IS {chance*100}%")

if chance >= 0.5:
    print("RESULT: ADMITTED")
else:
    print("RESULT: NOT ADMITTED")

print()
print("-------------------------------------(.)-------------------------------------")