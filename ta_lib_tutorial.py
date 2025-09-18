#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TA-Lib 技术分析库学习教程
========================

学习如何使用TA-Lib进行技术分析：
1. 移动平均线 (MA)
2. 相对强弱指数 (RSI)
3. 布林带 (Bollinger Bands)
4. MACD指标
5. 随机指标 (Stochastic)
6. 威廉指标 (Williams %R)
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import talib
from datetime import datetime, timedelta
import yfinance as yf

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("📈 TA-Lib 技术分析库学习教程")
print("=" * 60)

# =============================================================================
# 1. 数据准备
# =============================================================================
print("\n📊 1. 数据准备")
print("-" * 30)

# 下载股票数据
print("下载股票数据...")
try:
    # 下载苹果股票数据
    ticker = "AAPL"
    stock = yf.download(ticker, start="2023-01-01", end="2024-01-01")
    
    if stock.empty:
        print("❌ 无法下载数据，使用模拟数据")
        # 创建模拟数据
        dates = pd.date_range(start="2023-01-01", end="2024-01-01", freq="D")
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(len(dates)) * 0.5)
        
        stock = pd.DataFrame({
            'Open': prices + np.random.randn(len(dates)) * 0.1,
            'High': prices + np.abs(np.random.randn(len(dates)) * 0.2),
            'Low': prices - np.abs(np.random.randn(len(dates)) * 0.2),
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, len(dates))
        }, index=dates)
    
    print(f"✅ 数据下载成功: {len(stock)} 个交易日")
    print(f"数据范围: {stock.index[0].date()} 到 {stock.index[-1].date()}")
    
except Exception as e:
    print(f"❌ 下载失败: {e}")
    print("使用模拟数据...")
    
    # 创建模拟数据
    dates = pd.date_range(start="2023-01-01", end="2024-01-01", freq="D")
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(len(dates)) * 0.5)
    
    stock = pd.DataFrame({
        'Open': prices + np.random.randn(len(dates)) * 0.1,
        'High': prices + np.abs(np.random.randn(len(dates)) * 0.2),
        'Low': prices - np.abs(np.random.randn(len(dates)) * 0.2),
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, len(dates))
    }, index=dates)

# 提取OHLCV数据，确保数据类型为float64，并处理维度问题
open_prices = np.array(stock['Open'].values, dtype=np.float64)
high_prices = np.array(stock['High'].values, dtype=np.float64)
low_prices = np.array(stock['Low'].values, dtype=np.float64)
close_prices = np.array(stock['Close'].values, dtype=np.float64)
volume = np.array(stock['Volume'].values, dtype=np.float64)

# 确保数组是一维的
if open_prices.ndim > 1:
    open_prices = open_prices.flatten()
if high_prices.ndim > 1:
    high_prices = high_prices.flatten()
if low_prices.ndim > 1:
    low_prices = low_prices.flatten()
if close_prices.ndim > 1:
    close_prices = close_prices.flatten()
if volume.ndim > 1:
    volume = volume.flatten()

print(f"开盘价范围: {open_prices.min():.2f} - {open_prices.max():.2f}")
print(f"收盘价范围: {close_prices.min():.2f} - {close_prices.max():.2f}")

# =============================================================================
# 2. 移动平均线 (Moving Averages)
# =============================================================================
print("\n📈 2. 移动平均线 (Moving Averages)")
print("-" * 30)

# 计算不同周期的移动平均线
ma_5 = talib.SMA(close_prices, timeperiod=5)
ma_10 = talib.SMA(close_prices, timeperiod=10)
ma_20 = talib.SMA(close_prices, timeperiod=20)
ma_50 = talib.SMA(close_prices, timeperiod=50)

# 指数移动平均线
ema_12 = talib.EMA(close_prices, timeperiod=12)
ema_26 = talib.EMA(close_prices, timeperiod=26)

print("移动平均线计算完成:")
print(f"MA5: {ma_5[-1]:.2f}")
print(f"MA10: {ma_10[-1]:.2f}")
print(f"MA20: {ma_20[-1]:.2f}")
print(f"MA50: {ma_50[-1]:.2f}")
print(f"EMA12: {ema_12[-1]:.2f}")
print(f"EMA26: {ema_26[-1]:.2f}")

# =============================================================================
# 3. 相对强弱指数 (RSI)
# =============================================================================
print("\n📊 3. 相对强弱指数 (RSI)")
print("-" * 30)

# 计算RSI
rsi_14 = talib.RSI(close_prices, timeperiod=14)
rsi_21 = talib.RSI(close_prices, timeperiod=21)

print("RSI指标:")
print(f"RSI(14): {rsi_14[-1]:.2f}")
print(f"RSI(21): {rsi_21[-1]:.2f}")

# RSI信号判断
def rsi_signal(rsi_value):
    if rsi_value > 70:
        return "超买 (卖出信号)"
    elif rsi_value < 30:
        return "超卖 (买入信号)"
    else:
        return "中性"

print(f"当前RSI(14)信号: {rsi_signal(rsi_14[-1])}")

# =============================================================================
# 4. 布林带 (Bollinger Bands)
# =============================================================================
print("\n📉 4. 布林带 (Bollinger Bands)")
print("-" * 30)

# 计算布林带
bb_upper, bb_middle, bb_lower = talib.BBANDS(close_prices, timeperiod=20, nbdevup=2, nbdevdn=2)

print("布林带指标:")
print(f"上轨: {bb_upper[-1]:.2f}")
print(f"中轨: {bb_middle[-1]:.2f}")
print(f"下轨: {bb_lower[-1]:.2f}")

# 布林带信号判断
current_price = close_prices[-1]
if current_price > bb_upper[-1]:
    bb_signal = "价格突破上轨 (可能回调)"
elif current_price < bb_lower[-1]:
    bb_signal = "价格跌破下轨 (可能反弹)"
else:
    bb_signal = "价格在布林带内 (正常波动)"

print(f"布林带信号: {bb_signal}")

# =============================================================================
# 5. MACD指标
# =============================================================================
print("\n📊 5. MACD指标")
print("-" * 30)

# 计算MACD
macd, macd_signal, macd_hist = talib.MACD(close_prices, fastperiod=12, slowperiod=26, signalperiod=9)

print("MACD指标:")
print(f"MACD线: {macd[-1]:.4f}")
print(f"信号线: {macd_signal[-1]:.4f}")
print(f"MACD柱: {macd_hist[-1]:.4f}")

# MACD信号判断
if macd[-1] > macd_signal[-1] and macd[-2] <= macd_signal[-2]:
    macd_signal_text = "金叉 (买入信号)"
elif macd[-1] < macd_signal[-1] and macd[-2] >= macd_signal[-2]:
    macd_signal_text = "死叉 (卖出信号)"
else:
    macd_signal_text = "无明确信号"

print(f"MACD信号: {macd_signal_text}")

# =============================================================================
# 6. 随机指标 (Stochastic)
# =============================================================================
print("\n📈 6. 随机指标 (Stochastic)")
print("-" * 30)

# 计算随机指标
slowk, slowd = talib.STOCH(high_prices, low_prices, close_prices, 
                          fastk_period=14, slowk_period=3, slowd_period=3)

print("随机指标:")
print(f"K值: {slowk[-1]:.2f}")
print(f"D值: {slowd[-1]:.2f}")

# 随机指标信号判断
def stoch_signal(k, d):
    if k > 80 and d > 80:
        return "超买 (卖出信号)"
    elif k < 20 and d < 20:
        return "超卖 (买入信号)"
    elif k > d:
        return "K线上穿D线 (买入信号)"
    elif k < d:
        return "K线下穿D线 (卖出信号)"
    else:
        return "无明确信号"

print(f"随机指标信号: {stoch_signal(slowk[-1], slowd[-1])}")

# =============================================================================
# 7. 威廉指标 (Williams %R)
# =============================================================================
print("\n📊 7. 威廉指标 (Williams %R)")
print("-" * 30)

# 计算威廉指标
willr = talib.WILLR(high_prices, low_prices, close_prices, timeperiod=14)

print(f"威廉指标: {willr[-1]:.2f}")

# 威廉指标信号判断
if willr[-1] > -20:
    willr_signal = "超买 (卖出信号)"
elif willr[-1] < -80:
    willr_signal = "超卖 (买入信号)"
else:
    willr_signal = "中性"

print(f"威廉指标信号: {willr_signal}")

# =============================================================================
# 8. 成交量指标
# =============================================================================
print("\n📊 8. 成交量指标")
print("-" * 30)

# 成交量移动平均
volume_ma = talib.SMA(volume, timeperiod=20)

# 成交量比率
volume_ratio = volume[-1] / volume_ma[-1]

print(f"当前成交量: {volume[-1]:,}")
print(f"成交量MA20: {volume_ma[-1]:,}")
print(f"成交量比率: {volume_ratio:.2f}")

if volume_ratio > 1.5:
    volume_signal = "放量 (关注)"
elif volume_ratio < 0.5:
    volume_signal = "缩量 (谨慎)"
else:
    volume_signal = "正常"

print(f"成交量信号: {volume_signal}")

# =============================================================================
# 9. 综合信号分析
# =============================================================================
print("\n🎯 9. 综合信号分析")
print("-" * 30)

# 收集所有信号
signals = {
    "RSI": rsi_signal(rsi_14[-1]),
    "布林带": bb_signal,
    "MACD": macd_signal_text,
    "随机指标": stoch_signal(slowk[-1], slowd[-1]),
    "威廉指标": willr_signal,
    "成交量": volume_signal
}

print("所有技术指标信号:")
for indicator, signal in signals.items():
    print(f"  {indicator}: {signal}")

# 计算综合评分
buy_signals = 0
sell_signals = 0

for signal in signals.values():
    if "买入" in signal or "超卖" in signal or "金叉" in signal:
        buy_signals += 1
    elif "卖出" in signal or "超买" in signal or "死叉" in signal:
        sell_signals += 1

print(f"\n综合评分:")
print(f"买入信号: {buy_signals}")
print(f"卖出信号: {sell_signals}")

if buy_signals > sell_signals:
    overall_signal = "偏多 (建议关注买入机会)"
elif sell_signals > buy_signals:
    overall_signal = "偏空 (建议关注卖出机会)"
else:
    overall_signal = "中性 (观望)"

print(f"总体判断: {overall_signal}")

# =============================================================================
# 10. 数据可视化
# =============================================================================
print("\n📊 10. 数据可视化")
print("-" * 30)

try:
    # 创建图表
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # 子图1: 价格和移动平均线
    axes[0].plot(stock.index[-100:], close_prices[-100:], label='收盘价', linewidth=2)
    axes[0].plot(stock.index[-100:], ma_5[-100:], label='MA5', alpha=0.7)
    axes[0].plot(stock.index[-100:], ma_20[-100:], label='MA20', alpha=0.7)
    axes[0].plot(stock.index[-100:], bb_upper[-100:], label='布林带上轨', alpha=0.5, linestyle='--')
    axes[0].plot(stock.index[-100:], bb_lower[-100:], label='布林带下轨', alpha=0.5, linestyle='--')
    axes[0].set_title('价格走势与移动平均线')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 子图2: RSI
    axes[1].plot(stock.index[-100:], rsi_14[-100:], label='RSI(14)', color='orange')
    axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.7, label='超买线')
    axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.7, label='超卖线')
    axes[1].set_title('RSI相对强弱指数')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 子图3: MACD
    axes[2].plot(stock.index[-100:], macd[-100:], label='MACD', color='blue')
    axes[2].plot(stock.index[-100:], macd_signal[-100:], label='信号线', color='red')
    axes[2].bar(stock.index[-100:], macd_hist[-100:], label='MACD柱', alpha=0.6)
    axes[2].set_title('MACD指标')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ta_lib_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ 图表已保存为: ta_lib_analysis.png")
    
except Exception as e:
    print(f"❌ 图表生成失败: {e}")

# =============================================================================
# 11. 保存分析结果
# =============================================================================
print("\n💾 11. 保存分析结果")
print("-" * 30)

try:
    # 创建完整的分析结果DataFrame，包含所有技术指标
    analysis_data = pd.DataFrame({
        '日期': stock.index,
        '开盘价': open_prices,
        '最高价': high_prices,
        '最低价': low_prices,
        '收盘价': close_prices,
        '成交量': volume,
        'MA5': ma_5,
        'MA10': ma_10,
        'MA20': ma_20,
        'MA50': ma_50,
        'EMA12': ema_12,
        'EMA26': ema_26,
        'RSI_14': rsi_14,
        'RSI_21': rsi_21,
        'MACD': macd,
        'MACD_信号线': macd_signal,
        'MACD_柱': macd_hist,
        '布林带上轨': bb_upper,
        '布林带中轨': bb_middle,
        '布林带下轨': bb_lower,
        '随机指标K': slowk,
        '随机指标D': slowd,
        '威廉指标': willr,
        '成交量MA20': talib.SMA(volume, timeperiod=20)
    })
    
    # 保存到CSV
    analysis_data.to_csv('ta_lib_analysis.csv', index=False, encoding='utf-8-sig')
    print("✅ 分析结果已保存为: ta_lib_analysis.csv")
    
    # 保存到Excel
    analysis_data.to_excel('ta_lib_analysis.xlsx', index=False, engine='openpyxl')
    print("✅ 分析结果已保存为: ta_lib_analysis.xlsx")
    
    # 保存技术指标摘要
    with open('ta_lib_summary.txt', 'w', encoding='utf-8') as f:
        f.write("TA-Lib 技术分析摘要\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"分析日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据期间: {stock.index[0].date()} 到 {stock.index[-1].date()}\n")
        f.write(f"数据点数: {len(stock)}\n\n")
        
        f.write("当前技术指标:\n")
        f.write(f"收盘价: {close_prices[-1]:.2f}\n")
        f.write(f"MA5: {ma_5[-1]:.2f}\n")
        f.write(f"MA20: {ma_20[-1]:.2f}\n")
        f.write(f"RSI(14): {rsi_14[-1]:.2f}\n")
        f.write(f"MACD: {macd[-1]:.4f}\n\n")
        
        f.write("技术信号:\n")
        for indicator, signal in signals.items():
            f.write(f"{indicator}: {signal}\n")
        
        f.write(f"\n总体判断: {overall_signal}\n")
    
    print("✅ 技术分析摘要已保存为: ta_lib_summary.txt")
    
except Exception as e:
    print(f"❌ 保存失败: {e}")

print("\n🎉 TA-Lib 学习教程完成！")
print("=" * 60)
print("📚 学习要点总结:")
print("1. 移动平均线 - 趋势判断")
print("2. RSI - 超买超卖判断")
print("3. 布林带 - 价格波动范围")
print("4. MACD - 趋势变化信号")
print("5. 随机指标 - 短期买卖信号")
print("6. 威廉指标 - 超买超卖判断")
print("7. 成交量分析 - 确认信号强度")
print("8. 综合信号 - 多指标验证")
