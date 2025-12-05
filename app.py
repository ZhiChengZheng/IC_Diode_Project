import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. 页面配置与标题 ---
st.set_page_config(page_title="PN结 I-V 特性仿真", layout="wide")

st.title("⚡ TCAD 题目 1：PN结 I-V 特性仿真与指数模型拟合")
st.markdown(r"""
**作业目标**: 使用 Shockley 二极管模型模拟 PN 结 I-V 特性，并在对数坐标下提取理想因子 $n$ 和饱和电流 $I_s$。

$$ I = I_s (e^{\frac{qV}{nkT}} - 1) $$
""")
st.divider()

# --- 物理常数 ---
k = 1.380649e-23  # Boltzmann constant (J/K)
q = 1.602176e-19  # Electron charge (C)

# --- 2. 侧边栏：物理参数设置 ---
with st.sidebar:
    st.header("⚙️ 1. 器件物理参数 (Device Physics)")
    
    T = st.slider("温度 $T$ (Kelvin)", 200, 400, 300)
    
    Is_base = st.number_input("饱和电流 $I_s$ (A)", 
                              value=1e-12, 
                              format="%.1e", 
                              help="反映器件尺寸和材料特性。")
    
    n_factor = st.slider("理想因子 $n$ (设定的真值)", 
                         1.0, 2.0, 1.05, step=0.01)
    
    st.header("🎛️ 2. 测量环境 (Measurement)")
    # 新增：模拟真实仪器的底噪
    noise_floor = st.select_slider("仪器底噪水平 (Noise Floor)", 
                                   options=[0.0, 1e-10, 1e-9, 1e-8, 1e-7], 
                                   value=1e-9,
                                   format_func=lambda x: f"{x:.0e} A")

    v_min = st.number_input("最小电压 $V_{min}$ (V)", value=-1.0)
    v_max = st.number_input("最大电压 $V_{max}$ (V)", value=0.8)
    steps = st.slider("扫描步数", 50, 500, 200)

    Vt_thermal = (k * T) / q
    st.metric("热电压 $V_T = kT/q$", f"{Vt_thermal*1000:.2f} mV")

# --- 3. 核心物理引擎 ---
def diode_current(v, i_s, n, temp):
    vt = (k * temp) / q 
    exponent = v / (n * vt)
    # 数值稳定性处理
    current = np.where(exponent < 100, i_s * (np.exp(exponent) - 1), i_s * np.exp(exponent))
    return current

# 生成数据
voltage = np.linspace(v_min, v_max, steps)
ideal_current = diode_current(voltage, Is_base, n_factor, T)

# 添加噪声 (模拟真实测量)
# 噪声由两部分组成：1. 散粒噪声(与电流成正比) 2. 仪器热噪声(固定底噪)
np.random.seed(42) # 固定随机种子，保证演示时波动不乱跳
shot_noise = ideal_current * 0.01 * np.random.normal(size=len(voltage)) # 1% 的相对误差
instr_noise = noise_floor * np.random.normal(size=len(voltage)) # 固定底噪

measured_current = ideal_current + shot_noise + instr_noise

df = pd.DataFrame({"Voltage (V)": voltage, "Current (A)": measured_current})

# --- 4. 结果可视化 ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 线性坐标 (Linear Scale)") 
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(voltage, measured_current, '.', markersize=2, color='#1f77b4', label='Measured')
    ax1.plot(voltage, ideal_current, '-', linewidth=1, color='orange', alpha=0.6, label='Ideal Model')
    ax1.set_xlabel("Voltage (V)")
    ax1.set_ylabel("Current (A)")
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.subheader("📈 半对数坐标 (Log Scale)") 
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    # 过滤掉负电流和零电流，防止 log 报错
    pos_mask = (df['Voltage (V)'] > 0) & (df['Current (A)'] > 1e-15)
    pos_bias_df = df[pos_mask]
    
    ax2.semilogy(pos_bias_df['Voltage (V)'], pos_bias_df['Current (A)'], 
                 '.', color='#d62728', markersize=3, label='Log(I) Data')
    
    ax2.set_xlabel("Voltage (V)")
    ax2.set_ylabel("Log Current (A)")
    ax2.grid(True, which="both", linestyle=':', alpha=0.6)
    ax2.legend()
    st.pyplot(fig2)

# --- 5. 参数提取 ---
st.divider()
st.header("🔬 3. 参数提取 (Parameter Extraction)") 

st.info("💡 提示：由于低电压区受噪声底噪影响，高电压区可能受大注入效应影响（本模型未包含电阻，但数据有点波动），请拖动滑块选择最直的线性区域进行拟合。")

# 动态设置滑块范围
slide_min = float(max(0.0, v_min))
slide_max = float(v_max)
default_start = float(slide_max * 0.4)
default_end = float(slide_max * 0.9)

# 交互式滑块
range_col1, range_col2 = st.columns(2)
with range_col1:
    fit_start = st.slider("拟合起始电压 (V)", slide_min, slide_max, default_start, step=0.05)
with range_col2:
    fit_end = st.slider("拟合结束电压 (V)", slide_min, slide_max, default_end, step=0.05)

# 数据筛选与拟合
# 关键修复：增加 Current > 1e-20 的筛选，防止 log 遇到负数或 0
fit_mask = (df['Voltage (V)'] >= fit_start) & \
           (df['Voltage (V)'] <= fit_end) & \
           (df['Current (A)'] > 1e-20)
fit_data = df[fit_mask]

if len(fit_data) > 5:
    Y = np.log(fit_data['Current (A)']) # ln(I)
    X = fit_data['Voltage (V)']
    
    # 线性回归: ln(I) = slope * V + intercept
    slope, intercept = np.polyfit(X, Y, 1)
    
    # 反推物理参数
    # Slope = q / (n * k * T)  =>  n = q / (slope * k * T)
    # Intercept = ln(Is)       =>  Is = exp(intercept)
    Vt_calc = (k * T) / q
    n_extracted = 1 / (slope * Vt_calc)
    Is_extracted = np.exp(intercept)
    
    # 展示结果
    res_col1, res_col2, res_col3 = st.columns(3)
    
    res_col1.metric("提取的理想因子 n", 
                    f"{n_extracted:.4f}", 
                    delta=f"误差: {(n_extracted - n_factor)/n_factor:.2%}",
                    delta_color="inverse")
                    
    res_col2.metric("提取的 Is", 
                    f"{Is_extracted:.2e} A",
                    delta=f"设值: {Is_base:.2e} A",
                    delta_color="off")

    r_squared = 1 - (np.sum((Y - (slope * X + intercept))**2) / np.sum((Y - Y.mean())**2))
    res_col3.metric("拟合优度 R²", f"{r_squared:.4f}", help="越接近 1 表示线性度越好")

    # 绘制拟合线
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    # 原数据
    ax3.plot(pos_bias_df['Voltage (V)'], np.log(pos_bias_df['Current (A)']), 
             '.', color='lightgray', label='Raw Data')
    # 拟合用的数据段
    ax3.plot(X, Y, '.', color='orange', label='Selected Region')
    # 拟合线
    x_line = np.linspace(fit_start, fit_end, 100)
    y_line = slope * x_line + intercept
    ax3.plot(x_line, y_line, 'r--', linewidth=2, label=f'Fit: n={n_extracted:.2f}')
    
    ax3.set_xlabel("Voltage (V)")
    ax3.set_ylabel("ln(Current)")
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.5)
    st.pyplot(fig3)

else:
    st.warning("⚠️ 选定区间内的有效数据点不足，无法拟合。请检查电压范围或数据有效性。")

# --- 6. 数据下载 ---
st.divider()
csv = df.to_csv(index=False).encode('utf-8')
st.download_button("📥 下载实验数据 CSV", csv, "iv_curve_data.csv", "text/csv")
