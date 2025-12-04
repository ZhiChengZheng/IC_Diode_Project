import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- 1. 页面配置与标题 ---
st.set_page_config(page_title="PN结 TCAD 交互仿真", layout="wide")

st.title("⚡ IC导论大作业：PN结 I-V 特性仿真与参数提取")
st.markdown("""
**小组成员贡献说明**:
* 成员A: 负责 Python 交互界面开发与逻辑实现。
* 成员B: 负责物理模型推导与文档撰写。
* 成员C: 负责数据校验与 PPT 制作。
""")
st.divider()

# --- 2. 侧边栏：物理参数设置 (模拟 TCAD 结构定义) ---
st.sidebar.header("1. 器件结构参数设置")

# 物理常数
k = 1.380649e-23  # Boltzmann constant
q = 1.602176e-19  # Electron charge

# 用户可调节的参数
T = st.sidebar.slider("温度 T (Kelvin)", 200, 400, 300)
Is_base = st.sidebar.number_input("饱和电流 Is (Amps)", value=1e-12, format="%.1e")
n_factor = st.sidebar.slider("理想因子 (Ideality Factor) n", 1.0, 2.0, 1.05, step=0.01)

# 电压扫描范围
st.sidebar.header("2. 仿真设置 (Voltage Sweep)")
v_min = st.sidebar.number_input("最小电压 (V)", value=-2.0)
v_max = st.sidebar.number_input("最大电压 (V)", value=1.0)
steps = st.sidebar.slider("扫描步数", 50, 500, 200)

# --- 3. 核心物理引擎 (模拟 TCAD 求解) ---
# 使用肖克利方程模拟 I-V 特性
# I = Is * (exp(qV / nkT) - 1)

def diode_current(v, i_s, n, temp):
    vt = (k * temp) / q  # 热电压
    return i_s * (np.exp(v / (n * vt)) - 1)

# 生成数据
voltage = np.linspace(v_min, v_max, steps)
# 添加一点随机噪声，模拟真实测量/TCAD网格误差
noise = np.random.normal(0, Is_base * 0.05, size=len(voltage)) 
current = diode_current(voltage, Is_base, n_factor, T) + noise

# 创建 DataFrame
df = pd.DataFrame({"Voltage (V)": voltage, "Current (A)": current})

# --- 修正点：这里必须使用 "Current (A)" 而不是 "Current" ---
df['Abs_Current'] = df['Current (A)'].abs() # 用于对数绘图

# --- 4. 结果可视化 (Output Curves) ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 线性坐标 I-V 曲线")
    fig1, ax1 = plt.subplots()
    ax1.plot(df['Voltage (V)'], df['Current (A)'], color='blue', label='I-V Curve')
    ax1.set_xlabel("Voltage (V)")
    ax1.set_ylabel("Current (A)")
    ax1.grid(True)
    ax1.axhline(0, color='black', linewidth=0.5)
    ax1.axvline(0, color='black', linewidth=0.5)
    st.pyplot(fig1)

with col2:
    st.subheader("📈 半对数坐标 I-V 曲线 (Log Scale)")
    # 提取对数坐标下的线性区
    fig2, ax2 = plt.subplots()
    # 只画正偏部分，且取绝对值
    pos_bias = df[df['Voltage (V)'] > 0]
    ax2.semilogy(pos_bias['Voltage (V)'], pos_bias['Abs_Current'], color='red', label='Log(I)-V')
    ax2.set_xlabel("Voltage (V)")
    ax2.set_ylabel("Log Current (A)")
    ax2.grid(True, which="both")
    st.pyplot(fig2)

# --- 5. 参数提取与数学建模 ---
st.divider()
st.header("3. 模型拟合与参数提取")
st.markdown(r"目标：基于仿真数据，反向提取 $I_s$ 和 $n$。")
st.latex(r"I = I_s (e^{\frac{qV}{nkT}} - 1) \approx I_s e^{\frac{qV}{nkT}} \quad (\text{For } V \gg k T/q)")

# 选取拟合区域（通常是正偏开启后的线性区）
fit_v_min = st.slider("选择拟合区间的起始电压 (V)", 0.2, 0.8, 0.4)
fit_data = df[(df['Voltage (V)'] > fit_v_min) & (df['Voltage (V)'] < v_max)]

if len(fit_data) > 5:
    # 线性回归拟合 ln(I) vs V
    # ln(I) = ln(Is) + (q/nkT) * V
    # y = C + m * x
    
    Y = np.log(fit_data['Abs_Current'])
    X = fit_data['Voltage (V)']
    
    # 使用 numpy polyfit 进行一阶拟合
    slope, intercept = np.polyfit(X, Y, 1)
    
    # 核心计算：反推 n 和 Is
    Vt_calc = (k * T) / q
    n_extracted = 1 / (slope * Vt_calc)
    Is_extracted = np.exp(intercept)
    
    # 展示结果
    st.success(f"### 提取结果:")
    c1, c2, c3 = st.columns(3)
    c1.metric("提取的 n (Ideality Factor)", f"{n_extracted:.4f}", delta=f"{n_extracted - n_factor:.4f}")
    c2.metric("提取的 Is (Saturation Current)", f"{Is_extracted:.2e}", delta=f"{(Is_extracted - Is_base)/Is_base:.1%}")
    c3.metric("拟合区间斜率", f"{slope:.2f} dec/V")
    
    # 绘制拟合效果图
    st.caption("拟合效果验证：")
    fig3, ax3 = plt.subplots()
    ax3.plot(X, Y, 'o', label='Simulation Data', markersize=3, alpha=0.5)
    ax3.plot(X, slope * X + intercept, 'r-', label=f'Fit: n={n_extracted:.2f}')
    ax3.set_xlabel("Voltage (V)")
    ax3.set_ylabel("ln(Current)")
    ax3.legend()
    ax3.grid()
    st.pyplot(fig3)
    
else:
    st.warning("拟合区间内数据点过少，请调整电压范围或拟合起始电压。")

# --- 6. 导出数据 ---
st.divider()
csv = df.to_csv(index=False).encode('utf-8')
st.download_button("📥 下载仿真数据 (.csv)", csv, "pn_junction_data.csv", "text/csv")