import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- 1. 页面配置与标题 ---
# 设置页面布局为宽屏，并设置标题
st.set_page_config(page_title="PN结 I-V 特性仿真与参数提取", layout="wide")

st.title("⚡ TCAD 题目 1：PN结 I-V 特性仿真与指数模型拟合")
st.markdown("""
**作业目标**: 使用 Shockley 二极管模型模拟 PN 结 I-V 特性，并在对数坐标下提取理想因子 $n$ 和饱和电流 $I_s$。

**小组贡献说明**：请在此处填写各成员的具体贡献。
""")
st.divider()

# --- 物理常数 ---
k = 1.380649e-23  # Boltzmann constant (J/K)
q = 1.602176e-19  # Electron charge (C)

# --- 2. 侧边栏：物理参数设置 (模拟 TCAD 结构定义) ---
with st.sidebar:
    st.header("⚙️ 1. 器件物理参数设置 (模型输入)")

    # 用户可调节的参数
    T = st.slider("温度 $T$ (Kelvin)", 200, 400, 300, help="热噪声和载流子浓度会影响饱和电流和热电压。")
    
    # 饱和电流 Is，使用科学计数法格式化输入
    Is_base = st.number_input("饱和电流 $I_s$ (A)", 
                              value=1e-12, 
                              format="%.1e", 
                              help="通常为 $10^{-12} \sim 10^{-16}$ A 数量级，反映器件尺寸和材料特性。")
    
    # 理想因子 n
    n_factor = st.slider("理想因子 $n$", 
                         1.0, 2.0, 1.05, step=0.01, 
                         help="n=1 代表理想二极管，n=2 代表重组电流主导，实际器件通常在 1~2 之间。")
    
    st.header("📈 2. 仿真设置 (电压扫描)")
    v_min = st.number_input("最小电压 $V_{min}$ (V)", value=-2.0)
    v_max = st.number_input("最大电压 $V_{max}$ (V)", value=1.0)
    steps = st.slider("扫描步数", 100, 1000, 300)

    # 显示计算出的热电压
    Vt_thermal = (k * T) / q
    st.metric("热电压 $V_T = kT/q$", f"{Vt_thermal*1000:.2f} mV")

# --- 3. 核心物理引擎 (Shockley 方程) ---
# I = Is * (exp(qV / nkT) - 1) = Is * (exp(V / nVt) - 1)

def diode_current(v, i_s, n, temp):
    """Shockley Diode Equation."""
    vt = (k * temp) / q 
    # 防止除以零或指数过大
    exponent = v / (n * vt)
    # 对指数项进行数值稳定处理
    current = np.where(exponent < 700, i_s * (np.exp(exponent) - 1), i_s * np.exp(exponent))
    return current

# 生成数据
voltage = np.linspace(v_min, v_max, steps)
# 添加高斯噪声，模拟真实测量/TCAD网格误差。噪声强度为 Is_base 的 0.05%
noise_strength = Is_base * 0.0005 
current = diode_current(voltage, Is_base, n_factor, T) 
# 只在正偏且电流较大时添加相对噪声，反偏时噪声强度应是绝对的
current += np.random.normal(0, noise_strength, size=len(voltage))

# 创建 DataFrame，列名使用英文
df = pd.DataFrame({"Voltage (V)": voltage, "Current (A)": current})

# --- 4. 结果可视化 (Output Curves) ---
col1, col2 = st.columns(2)

# 4.1 线性坐标 I-V 曲线 (Linear Scale)
with col1:
    st.subheader("📊 线性坐标 I-V 曲线 (Linear Scale)") 
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(df['Voltage (V)'], df['Current (A)'], color='#1f77b4', linewidth=2, label=f'Simulated (n={n_factor}, $I_s$={Is_base:.2e} A)')
    # 轴标签改为英文
    ax1.set_xlabel("Voltage (V)", fontsize=12)
    ax1.set_ylabel("Current (A)", fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.axhline(0, color='black', linewidth=0.8, alpha=0.5)
    ax1.axvline(0, color='black', linewidth=0.8, alpha=0.5)
    ax1.ticklabel_format(axis='y', style='sci', scilimits=(0,0)) # 强制科学计数法
    ax1.legend()
    st.pyplot(fig1)

# 4.2 半对数坐标 I-V 曲线 (Log Scale)
with col2:
    st.subheader("📈 半对数坐标 $\ln(I)-V$ 曲线 (Log Scale)") 
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    # 提取正偏部分 (V>0) 且电流大于 $I_s$ 的部分进行对数绘图
    pos_bias_df = df[ (df['Voltage (V)'] > 0) & (df['Current (A)'] > Is_base*0.01) ] 
    
    # 绘制正偏电流的绝对值
    ax2.semilogy(pos_bias_df['Voltage (V)'], pos_bias_df['Current (A)'], 
                 'o', color='#d62728', markersize=3, label='Log(I) vs V Data')
    
    # 轴标签改为英文
    ax2.set_xlabel("Voltage (V)", fontsize=12)
    ax2.set_ylabel("Log Current (A)", fontsize=12)
    ax2.grid(True, which="both", linestyle=':', alpha=0.6)
    ax2.legend()
    st.pyplot(fig2)

# --- 5. 参数提取与数学建模 ---
st.divider()
st.header("🔬 3. 模型拟合与参数提取 (提取 $n$ 和 $I_s$)") 
st.markdown(r"""
**拟合原理**: 在正偏且 $V \gg V_T$ 时，二极管电流近似为：
$$I \approx I_s e^{\frac{qV}{nkT}} \quad \implies \quad \ln(I) \approx \ln(I_s) + \frac{q}{nkT} \cdot V$$
我们对 $\ln(I)$ vs $V$ 进行线性拟合 $\ln(I) = C + m \cdot V$，其中 $m$ 是斜率，$C$ 是截距。
由此反推：$$n = \frac{q}{kT \cdot m} \quad \text{和} \quad I_s = e^C$$
""")

# 选取拟合区域
fit_v_min = st.slider("选择拟合区间的起始电压 $V_{fit,min}$ (V)", 
                      min(0.2, v_max/2), max(0.8, v_max-0.2), 0.4, step=0.05, 
                      help="选择正偏线性区，通常在 0.4V 到 0.8V 之间。")
fit_v_max = st.slider("选择拟合区间的结束电压 $V_{fit,max}$ (V)", 
                      fit_v_min, v_max, v_max-0.1, step=0.05, 
                      help="结束电压不宜太靠近 $V_{max}$ 以避免系列电阻效应的影响。")

fit_data = df[(df['Voltage (V)'] >= fit_v_min) & (df['Voltage (V)'] <= fit_v_max) & (df['Current (A)'] > 0)]

if len(fit_data) > 5:
    # 提取 ln(I) 和 V
    Y = np.log(fit_data['Current (A)'])
    X = fit_data['Voltage (V)']
    
    # 线性拟合 Y = m * X + C
    slope, intercept = np.polyfit(X, Y, 1)
    
    # 核心计算：反推 n 和 Is
    Vt_calc = (k * T) / q
    n_extracted = 1 / (slope * Vt_calc)
    Is_extracted = np.exp(intercept)
    
    # --- 结果展示 ---
    st.success(f"### ✅ 参数提取结果 (T={T} K):") 
    c1, c2, c3 = st.columns(3)
    
    # 计算误差
    n_delta = n_extracted - n_factor
    Is_delta_percent = (Is_extracted - Is_base) / Is_base * 100
    
    # 指标标签改为英文
    c1.metric("Extracted $n$ (Ideality Factor)", 
              f"{n_extracted:.4f}", 
              delta=f"Original: {n_factor:.4f} (Diff: {n_delta:.4f})")
              
    c2.metric("Extracted $I_s$ (Saturation Current)", 
              f"{Is_extracted:.2e} A", 
              delta=f"Original: {Is_base:.2e} A (Error: {Is_delta_percent:.1f}%)")
              
    c3.metric("Fit Slope $m$ ($q/nkT$)", 
              f"{slope:.2f} (1/V)", 
              help="理想情况下，斜率应为 $1/V_T \\approx 38.6$ (n=1, T=300K)。")
    
    st.caption(f"**拟合区间**: ${fit_v_min} V$ 至 ${fit_v_max} V$.") 
    
    # 绘制拟合效果图
    st.subheader("拟合效果验证图：$\ln(I)$ vs $V$") 
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    
    # 绘制原始数据
    all_log_data_df = df[(df['Voltage (V)'] > 0) & (df['Current (A)'] > Is_base*0.01)]
    ax3.plot(all_log_data_df['Voltage (V)'], np.log(all_log_data_df['Current (A)']), 
             'o', color='gray', label='Simulation Data (All)', markersize=3, alpha=0.3) 

    # 绘制拟合数据点
    ax3.plot(X, Y, 
             'o', color='#ff7f0e', label='Data Used for Fit', markersize=4) 

    # 绘制拟合直线
    X_fit_line = np.linspace(X.min(), X.max(), 10)
    ax3.plot(X_fit_line, slope * X_fit_line + intercept, 
             'r-', 
             linewidth=2,
             label=f'Linear Fit Line (n={n_extracted:.2f})') 
             
    # 轴标签为英文
    ax3.set_xlabel("Voltage (V)", fontsize=12)
    ax3.set_ylabel("Log Current $\ln(I)$", fontsize=12)
    ax3.legend()
    ax3.grid(True, linestyle=':', alpha=0.7)
    st.pyplot(fig3)
    
else:
    st.warning("⚠️ 拟合区间内正偏电流数据点过少或电流值太小，无法进行对数拟合。请调整电压范围或拟合起始/结束电压。")

# --- 6. 导出数据 ---
st.divider()
st.subheader("📋 仿真数据下载") 
csv = df.to_csv(index=False).encode('utf-8')
st.download_button(
    "📥 下载仿真数据 (.csv)",
    csv, 
    "pn_junction_simulation_data.csv", 
    "text/csv",
    key='download-csv'
)
st.caption("包含电压 (V) 和电流 (A) 的原始仿真数据。") 
