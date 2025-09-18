#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行 Hyperopt 示例
================

这个脚本帮你运行不同的Hyperopt示例
"""

import subprocess
import sys
import os

def run_script(script_name, description):
    """运行指定的脚本"""
    print(f"\n{'='*60}")
    print(f"🚀 运行: {description}")
    print(f"脚本: {script_name}")
    print('='*60)
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ 运行成功!")
            print(result.stdout)
        else:
            print("❌ 运行失败!")
            print("错误输出:", result.stderr)
            
    except subprocess.TimeoutExpired:
        print("⏰ 运行超时 (5分钟)")
    except Exception as e:
        print(f"❌ 运行出错: {e}")

def main():
    print("🎯 Hyperopt 示例运行器")
    print("=" * 60)
    
    # 检查文件是否存在
    scripts = [
        ("hyperopt_quickstart_fixed.py", "快速入门示例 (无警告版本)"),
        ("hyperopt_svm_optimized.py", "优化的SVM示例"),
        ("hyperopt_tutorial.py", "完整教程示例"),
        ("ml.py", "原始示例")
    ]
    
    available_scripts = []
    for script, desc in scripts:
        if os.path.exists(script):
            available_scripts.append((script, desc))
            print(f"✅ 找到: {script} - {desc}")
        else:
            print(f"❌ 未找到: {script}")
    
    if not available_scripts:
        print("\n❌ 没有找到可运行的脚本!")
        return
    
    print(f"\n📋 找到 {len(available_scripts)} 个可运行的脚本")
    
    # 运行脚本
    for script, desc in available_scripts:
        run_script(script, desc)
        
        # 询问是否继续
        if len(available_scripts) > 1:
            response = input(f"\n按 Enter 继续下一个示例，或输入 'q' 退出: ").strip().lower()
            if response == 'q':
                break
    
    print("\n🎉 所有示例运行完成!")

if __name__ == "__main__":
    main()
