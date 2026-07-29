import math as math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'Meiryo'
mpl.rcParams['axes.unicode_minus'] = False

def NNFw12(S,rho,Vx,Vy,CNN,CNF,XN,XF,XG):
    a = math.atan(Vy/Vx)
    NN = rho*Vx**2*CNN*a*S/2
    NF = rho*Vx**2*CNF*a*S/2
    x1 = XN - XG
    x2 = XG - XF
    w2 = (x1*(NF-NN)+2*NF*x2)/(x2*(x1+x2))
    w1 = (x2*(NN-NF)+2*NN*x1)/(x1*(x1+x2))
    return NN,NF,w1,w2

def V(x,NN,NF,w1,w2,XN,XF,XG):
    V = np.arange(0)
    x1 = XN - XG
    x2 = XG - XF
    for value in x:
        if XG > value and value > XF:
            V1 = +NF - w2*(value-XF)
        else:
            if XG <= value and value < XN:
                V1 = +NF -w2*x2 -w1*(value - XG)
            else:
                V1 = 0
        V = np.append(V, V1)
    return V

def M(x,NN,NF,w1,w2,XN,XF,XG):
    x1 = XN - XG
    x2 = XG - XF
    M = np.arange(0)
    for value in x:
        if XG > value and value > XF:
            M1 = -NF*(value-XF) + (w2/2)*(value-XF)**2
        else:
            if XG <= value and value < XN:
                M1 = -NF*(value-XF) + w2*x2*(value-XG) + (w1/2)*(value-XG)**2 + (w2*x2**2)/2
            else:
                M1 = 0
        M = np.append(M, M1)
    return M

def Mtest(x,NG,XN,XF,XG):
    x1 = XN - XG
    x2 = XG - XF
    NN = x2*NG/(x1+x2)
    NF = x1*NG/(x1+x2)
    MtestArr = np.arange(0)
    for value in x:
        if XG > value and value > XF:
            M1 = -NF*(value-XF)
        else:
            if XG <= value and value < XN:
                M1 = -NN*(XN-value)
            else:
                M1 = 0
        MtestArr = np.append(MtestArr, M1)
    return MtestArr

S=0.06**2*math.pi
rho=1.23
Vx=48.784
Vy=9.000
CNN=2.00
CNF=8.33
XN=1.416
XF=0.227
XG=0.699

alpha = 2

# 法線力計算
NNs = NNFw12(S=S, rho=rho, Vx=Vx, Vy=Vy, CNN=CNN, CNF=CNF, XN=XN, XF=XF, XG=XG)
print(NNs)

# 飛翔中のモーメント計算
x = np.linspace(0,1.5,1000)
#plt.plot(x,M(x, *NNs, XN=XN, XF=XF, XG=XG))
#plt.grid()
#plt.show()

# 安全率を満たすテストの結果
NG = 50
while True:
    NG = NG + 10
    print(NG)
    MtestArr = Mtest(x, NG, XN, XF, XG)
    Mbase = M(x, *NNs, XN=XN, XF=XF, XG=XG)
    if np.all(np.abs(MtestArr) >= alpha * np.abs(Mbase)):
        break
    else:
        continue

plt.figure(figsize=(10,5))
plt.plot(x,MtestArr,label='test moment')
plt.plot(x,Mbase,label='base moment')
plt.legend(loc='best')
plt.grid(True)
#plt.title('計算試験用！データ適当！！')
plt.xlabel('x[m]')
plt.ylabel('M[Nm]')
plt.show()

print(NG)
minMtest = min(MtestArr)
minMbase = min(Mbase)
print("maxMtest:", minMtest)
print("minMbase:", minMbase)